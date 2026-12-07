"""针对 vLLM 0.27.1 的可选实验补丁，仅支持 TP=1、PP=2。

用于 NVIDIA + AMD 异构双卡流水线并行：把跨卡通信后端换成 CPU Gloo，
并让 PP 采样反馈经由 pinned host 内存中转。不修改任何镜像内文件。

启用方式：设置环境变量 GAN_HETERO_PP=1，并把本文件所在目录加入
PYTHONPATH（Python 启动时会自动导入 sitecustomize.py，从而在 vLLM
被加载前完成 monkey-patch）。
"""
import os
import sys
# 主开关：未设置 GAN_HETERO_PP=1 时整个文件不做任何事，vLLM 按原样运行。
if os.environ.get('GAN_HETERO_PP') == '1':
    import torch
    import torch.distributed as dist
    from vllm.platforms import current_platform
    from vllm.distributed import parallel_state as ps

    # CUDA(NCCL) 与 ROCm(RCCL) 之间没有统一的设备端通信后端，
    # 因此强制把分布式后端改成 CPU 上的 Gloo，跨卡数据经主机内存中转。
    # 同时改实例属性和类属性，防止 vLLM 内部某处重新读取默认值。
    current_platform.dist_backend = 'gloo'
    type(current_platform).dist_backend = 'gloo'

    if os.environ.get('GAN_MICROBATCH_CAP'):
        # 版本强相关的实验：限制每个 scheduler step 最多调度多少个请求，
        # 但不缩小总准入请求池（max_num_seqs），也不改变 decode 资格判断。
        # 实现方式是取 Scheduler.schedule 的源码，给两个调度循环的
        # while 条件追加 "len(num_scheduled_tokens) < cap"，
        # 再用 exec 重新编译并替换原方法。
        import inspect
        import textwrap
        from vllm.v1.core.sched import scheduler as scheduler_module
        cap = int(os.environ['GAN_MICROBATCH_CAP'])
        assert cap > 0
        source = textwrap.dedent(inspect.getsource(scheduler_module.Scheduler.schedule))
        # 这两个循环字符串必须与当前 vLLM 版本源码精确匹配；
        # 版本一旦变化，断言失败即拒绝加载补丁，避免静默打错位置。
        loops = [
            'while req_index < len(self.running) and token_budget > 0:',
            'while (self.waiting or self.skipped_waiting) and token_budget > 0:',
        ]
        for loop in loops:
            assert source.count(loop) == 1, 'Scheduler source changed; patch rejected'
            # 在循环条件末尾（冒号前）追加上限判断。
            source = source.replace(loop, loop[:-1] + f' and len(num_scheduled_tokens) < {cap}:')
        # 用 scheduler 模块自身的全局字典作为执行环境，
        # 保证补丁后的 schedule 能引用到原模块里的名字。
        namespace = {}
        exec(compile(source, '<gan-balanced-scheduler>', 'exec'),
             scheduler_module.__dict__, namespace)
        scheduler_module.Scheduler.schedule = namespace['schedule']
        print(f'GAN_MICROBATCH_CAP={cap}',file=sys.stderr, flush=True)

    # 包一层 GroupCoordinator.__init__：无论上层传什么后端参数，
    # 一律强制用 gloo 且禁用 device communicator（即不走 NCCL/RCCL）。
    original_init = ps.GroupCoordinator.__init__

    def group_init(self, group_ranks, local_rank, torch_distributed_backend,
                   use_device_communicator, **kwargs):
        original_init(self, group_ranks, local_rank, 'gloo', False, **kwargs)

    ps.GroupCoordinator.__init__ = group_init

    class OwnedWork:
        """包装一个 Gloo work 句柄，并持有对应的 pinned host 缓冲区。

        持有 buffer 引用是为了防止异步 isend/irecv 尚未完成时，
        pinned 内存的 Python 引用被回收导致悬空。
        """

        def __init__(self, work, buffer):
            self.work, self.buffer = work, buffer

        def wait(self):
            return self.work.wait()

    class BufferedSend:
        """包装后台线程池返回的 future，接口与 OwnedWork 对齐。

        调用 wait() 时阻塞到后台传输线程结束（含异常传播）。
        """

        def __init__(self, future):
            self.future = future

        def wait(self):
            return self.future.result()

    if os.environ.get('GAN_ASYNC_SEND') == '1':
        # 异步发送模式：只放宽 worker 步与步之间对发送缓冲区的所有权等待。
        # D2H 拷贝仍排在主 stream 上、先于后续模型计算入队，因此缓冲区
        # 复用顺序不变；同步版的 GroupCoordinator API 仍会立即 wait。
        from vllm.v1.worker import gpu_worker
        original_execute = gpu_worker.Worker.execute_model

        def pipelined_execute(self, *args, **kwargs):
            # 每次执行模型前，先整理上一步留下的待完成发送：
            # - BufferedSend（异步后台发送）移入 pending 列表延后处理；
            # - 其他句柄（OwnedWork）保留在 _pp_send_work 里，
            #   交回 vLLM 原生逻辑在合适的时机等待。
            keep = []
            pending = getattr(self, '_gan_buffered_sends', [])
            for handle in self._pp_send_work:
                if isinstance(handle, BufferedSend):
                    pending.append(handle)
                else:
                    keep.append(handle)
            self._pp_send_work = keep
            # 已完成的 future 立即收尾，把后台线程里的传输异常抛出来；
            # 未完成的继续留在 live 列表里挂着。
            live = []
            for handle in pending:
                if handle.future.done():
                    handle.wait()  # propagate completed transport errors
                else:
                    live.append(handle)
            # 即使对端变慢，也把挂起的发送数量压在 8 个以内，
            # 避免 pinned 内存被无限占用。
            while len(live) >= 8:
                live.pop(0).wait()
            self._gan_buffered_sends = live
            return original_execute(self, *args, **kwargs)

        gpu_worker.Worker.execute_model = pipelined_execute

    def send_dict(self, tensor_dict, dst=None, all_gather_group=None,
                  all_gather_tensors=None):
        """替换 GroupCoordinator.isend_tensor_dict：张量字典走 CPU Gloo。

        vLLM PP 原生实现用设备端 collectives 发送 hidden states 等张量；
        这里改为：每个 GPU 张量先拷入 pinned host 内存，再用 gloo isend
        发给下一个 rank，返回 wait 句柄列表（保持原 API 语义）。
        """
        if self.world_size == 1:
            return []
        # 本补丁只处理纯 PP 通信；带 all_gather 的组合场景直接拒绝。
        assert all_gather_group is None or all_gather_group.world_size == 1
        # 默认发给环中的下一个 rank（PP=2 时即另一个 rank）。
        dst = (self.rank_in_group + 1) % self.world_size if dst is None else dst
        # 把字典拆成 (key, 元数据) 列表和纯张量列表。
        metadata, tensors = ps._split_tensor_dict(tensor_dict)
        if os.environ.get('GAN_ASYNC_SEND') == '1':
            # 异步路径：D2H 拷贝 + Gloo 发送整体丢给单线程后台执行，
            # 调用方拿到 BufferedSend 句柄，可以稍后再 wait。
            from concurrent.futures import ThreadPoolExecutor
            if not hasattr(self, '_gan_sender'):
                self._gan_sender = ThreadPoolExecutor(max_workers=1)
            # 可选：先把所有张量 cat 成一个 flat 向量，只发一次。
            payloads = ([torch.cat([t.reshape(-1) for t in tensors])]
                        if os.environ.get('GAN_PACKED_TRANSPORT') == '1' else tensors)
            buffers = []
            for t in payloads:
                host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                host.copy_(t, non_blocking=True)  # 异步 D2H，入队主 stream
                buffers.append(host)
            # 记录当前 stream 事件，后台线程用它确认 D2H 已完成再发送。
            event = torch.cuda.current_stream().record_event()

            def transfer():
                # 先发元数据（pickle 小对象），再等 D2H 完成，最后逐个 isend。
                self.send_object(metadata, dst=dst)
                event.synchronize()
                works = [dist.isend(h, self.ranks[dst], group=self.cpu_group)
                         for h in buffers if h.numel()]
                for work in works:
                    work.wait()

            return [BufferedSend(self._gan_sender.submit(transfer))]
        # 同步路径：先发元数据。
        self.send_object(metadata, dst=dst)
        if os.environ.get('GAN_PACKED_TRANSPORT') == '1':
            # 打包模式：要求所有张量都在 GPU 上且 dtype 一致，
            # 拼成一个 flat 缓冲区，只做一次 D2H 和一次 isend。
            assert tensors and all(t.is_cuda and t.dtype == tensors[0].dtype for t in tensors)
            flat = torch.cat([t.reshape(-1) for t in tensors])
            host = torch.empty(flat.shape, dtype=flat.dtype, pin_memory=True)
            host.copy_(flat)
            return [OwnedWork(dist.isend(host, self.ranks[dst], group=self.cpu_group), host)]
        # 逐张量模式：每个张量单独拷到 pinned 内存再 isend。
        handles = []
        for t in tensors:
            if not t.numel():
                continue
            host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            host.copy_(t)  # 同步 D2H：CPU 端 Gloo 必须看到已完成的数据
            handles.append(OwnedWork(dist.isend(host, self.ranks[dst],
                                                group=self.cpu_group), host))
        return handles

    def recv_dict(self, src=None, all_gather_group=None, all_gather_tensors=None):
        """替换 GroupCoordinator.irecv_tensor_dict：与 send_dict 配套的接收侧。

        流程：先收元数据，再按元数据为每个张量准备 pinned host 缓冲区
        和 GPU 目标张量，irecv 到 host 后通过 callback 异步 H2D 拷回 GPU。
        """
        if self.world_size == 1:
            return None, [], []
        assert all_gather_group is None or all_gather_group.world_size == 1
        # 默认从环中的上一个 rank 接收。
        src = (self.rank_in_group - 1) % self.world_size if src is None else src
        metadata = self.recv_object(src=src)
        result, handles, callbacks = {}, [], []
        if os.environ.get('GAN_PACKED_TRANSPORT') == '1':
            # 打包模式：所有张量在发送端已 cat 成一个 flat 向量，
            # 这里一次 irecv 收齐，再按各张量的 size 切片 view 回原始形状。
            import math
            specs = [(k,v) for k,v in metadata if isinstance(v, ps.TensorMetadata)]
            assert specs and all(v.dtype == specs[0][1].dtype and str(v.device).startswith('cuda') for k,v in specs)
            count = sum(math.prod(v.size) for k,v in specs)
            host = torch.empty(count, dtype=specs[0][1].dtype, pin_memory=True)
            flat = torch.empty(count, dtype=host.dtype, device=specs[0][1].device)
            handles.append(OwnedWork(dist.irecv(host, self.ranks[src], group=self.cpu_group), host))
            # 等待 irecv 完成后，再把整块数据异步拷回 GPU。
            callbacks.append(lambda: flat.copy_(host, non_blocking=True))
            offset = 0
            for key,value in metadata:
                if isinstance(value, ps.TensorMetadata):
                    # 从 flat 中按偏移切出该张量，reshape 成原始形状。
                    n = math.prod(value.size)
                    result[key] = flat[offset:offset+n].view(value.size)
                    offset += n
                else:
                    result[key] = value
            return result, handles, callbacks
        # 逐张量模式：为每个张量分别分配 GPU 目标和 pinned host 缓冲。
        for key, value in metadata:
            if not isinstance(value, ps.TensorMetadata):
                result[key] = value
                continue
            target = torch.empty(value.size, dtype=value.dtype, device=value.device)
            result[key] = target
            if not target.numel():
                continue
            host = torch.empty(value.size, dtype=value.dtype, pin_memory=True)
            handles.append(OwnedWork(dist.irecv(host, self.ranks[src],
                                               group=self.cpu_group), host))
            # 注意默认参数绑定，避免闭包晚绑定问题；
            # H2D 用 non_blocking 依赖 pinned 内存才能异步。
            callbacks.append(lambda t=target, h=host: t.copy_(h, non_blocking=True))
        return result, handles, callbacks

    ps.GroupCoordinator.isend_tensor_dict = send_dict
    ps.GroupCoordinator.irecv_tensor_dict = recv_dict

    # ---- PP 采样反馈（rejection sampling feedback）补丁 ----
    # vLLM V1 的 PP 模式下，last rank 采样出的 token/计数需要广播回
    # 前面的 rank 用于 rejection sampling 校验。原生实现走设备端
    # broadcast，这里同样改成 pinned host 内存 + CPU Gloo。
    from vllm.v1.worker.gpu import pp_utils as pp
    original_prev = pp.PPHandler.get_prev_sampled_outputs

    if os.environ.get('GAN_SERIAL_PP') == '1':
        # 受控消融实验：只允许 1 个在途（in-flight）批次，并在下一步
        # 就消费它的反馈。如果保留正常的 PP-size 延迟，消融结论会失效。
        from collections import deque
        from vllm.config import VllmConfig
        # 把并发批次数硬编码为 1，实现串行 PP。
        VllmConfig.max_concurrent_batches = property(lambda self: 1)
        original_handler_init = pp.PPHandler.__init__

        def serial_handler_init(self, *args, **kwargs):
            original_handler_init(self, *args, **kwargs)
            # 非 last rank 的反馈队列只留一个槽位（None 占位）。
            if not self.is_last_rank:
                self.queue = deque([None])

        pp.PPHandler.__init__ = serial_handler_init

    def receive(self, batch):
        """替换 PPHandler.receive：在调度新批次时预发起反馈的接收。

        在 CPU 上先发起 broadcast irecv 到 pinned 缓冲区；
        真正的 H2D 拷贝推迟到 get_prev_sampled_outputs 需要数据时才做。
        """
        mask = pp.compute_need_sampled_mask(batch)
        if mask is None:
            return False
        n = batch.num_reqs
        if os.environ.get('GAN_PACKED_FEEDBACK') == '1':
            # 打包反馈：按字节打包而非转 token ID，以保留原生 dtype。
            # int64 token 矩阵 + int32 计数，统一放进一个 uint8 缓冲区。
            token_bytes = n * self.max_sample_len * 8
            host = torch.empty(token_bytes + 2*n*4, dtype=torch.uint8, pin_memory=True)
            flat = torch.empty_like(host, device=self.device)
            tokens = flat[:token_bytes].view(torch.int64).view(n, self.max_sample_len)
            counts = flat[token_bytes:].view(torch.int32).view(2, n)
            work = dist.broadcast(host, src=self.last_rank, group=self.broadcast_group,
                                  async_op=True)
            slot = pp.PendingRecv(None, tokens, counts[0], counts[1], batch.idx_mapping,
                                  batch.idx_mapping_np, mask,
                                  self.req_idx_gen_np[batch.idx_mapping_np])
            # 把传输句柄挂在槽位上，供 previous() 后续等待和拷贝。
            slot.packed_transfer = (work, host, flat)
            self.queue[-1] = slot
            return bool(mask.all())
        # 常规反馈路径：tokens(int64) 和 counts(int32) 分开两个 pinned 缓冲。
        host_tokens = torch.empty((n, self.max_sample_len), dtype=torch.int64,
                                  pin_memory=True)
        host_counts = torch.empty((2, n), dtype=torch.int32, pin_memory=True)
        works = [dist.broadcast(t, src=self.last_rank, group=self.broadcast_group,
                                async_op=True) for t in (host_tokens, host_counts)]
        tokens = torch.empty_like(host_tokens, device=self.device)
        counts = torch.empty_like(host_counts, device=self.device)
        slot = pp.PendingRecv(None, tokens, counts[0], counts[1], batch.idx_mapping,
                              batch.idx_mapping_np, mask,
                              self.req_idx_gen_np[batch.idx_mapping_np])
        slot.host_transfer = (works, host_tokens, host_counts, counts)
        self.queue[-1] = slot
        return bool(mask.all())

    def previous(self):
        """替换 PPHandler.get_prev_sampled_outputs：取出上一个批次的反馈。

        只有当队首微批真的需要反馈时才阻塞等待 Gloo 完成，
        然后在专用 broadcast stream 上做 H2D，避免阻塞主 stream。
        """
        slot = self.queue[0] if self.queue else None
        if slot is not None:
            if hasattr(slot, 'packed_transfer'):
                # 打包反馈路径：等 CPU 广播完成，整块拷回 GPU。
                work, host, flat = slot.packed_transfer
                work.wait()
                with torch.cuda.stream(self.broadcast_stream):
                    # 先让 broadcast stream 等待主 stream 上的分配完成，
                    # 保证写入的 GPU 内存已就绪，再异步 H2D。
                    self.broadcast_stream.wait_stream(self.main_stream)
                    flat.copy_(host, non_blocking=True)
                    # 记录事件供原生逻辑后续同步；record_stream 告诉
                    # CUDA 缓存分配器此存储正在被该 stream 使用。
                    slot.event = self.broadcast_stream.record_event()
                    flat.record_stream(self.broadcast_stream)
                return original_prev(self)
            # 常规反馈路径：等待两个 broadcast 都完成。
            works, ht, hc, counts = slot.host_transfer
            for work in works:
                work.wait()  # 只在该微批需要反馈时才等待
            with torch.cuda.stream(self.broadcast_stream):
                # GPU 侧张量是在主 stream 上分配的；写之前先建立顺序关系，
                # 并且当某请求被释放、原生逻辑提前丢弃该槽位（没等它的事件）
                # 时，record_stream 仍能保住底层存储不被提前复用。
                self.broadcast_stream.wait_stream(self.main_stream)
                slot.sampled_tokens.copy_(ht, non_blocking=True)
                counts.copy_(hc, non_blocking=True)
                slot.event = self.broadcast_stream.record_event()
                slot.sampled_tokens.record_stream(self.broadcast_stream)
                counts.record_stream(self.broadcast_stream)
        return original_prev(self)

    def broadcast(self, tokens, num_sampled, num_rejected, batch):
        """替换 PPHandler.broadcast：last rank 把采样结果广播给其他 rank。

        先等上一次广播的发送完成（复用/释放旧 pinned 缓冲），
        再把 tokens/counts 拷入新的 pinned 缓冲并发起异步 broadcast。
        """
        if pp.compute_need_sampled_mask(batch) is None:
            return
        # 等待上一轮发送结束，避免覆盖仍被使用的 pinned 缓冲区。
        for work in getattr(self, 'host_send_works', []):
            work.wait()
        if os.environ.get('GAN_PACKED_FEEDBACK') == '1':
            # 打包路径：按原始字节视图拼成一个 uint8 向量再广播。
            assert tokens.dtype == torch.int64
            assert num_sampled.dtype == num_rejected.dtype == torch.int32
            flat = torch.cat([t.contiguous().view(torch.uint8).reshape(-1)
                              for t in (tokens, num_sampled, num_rejected)])
            host = torch.empty(flat.shape, dtype=torch.uint8, pin_memory=True)
            host.copy_(flat)
            # 保留引用防止缓冲被提前回收。
            self.host_send_buffers = (host,)
            self.host_send_works = [dist.broadcast(host, src=self.last_rank,
                group=self.broadcast_group, async_op=True)]
            return
        # 常规路径：tokens 与 counts 分别拷入 pinned 缓冲后异步广播。
        ht = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=True)
        hc = torch.empty((2, num_sampled.numel()), dtype=torch.int32, pin_memory=True)
        ht.copy_(tokens)
        hc[0].copy_(num_sampled)
        hc[1].copy_(num_rejected)
        self.host_send_buffers = (ht, hc)
        self.host_send_works = [dist.broadcast(t, src=self.last_rank,
            group=self.broadcast_group, async_op=True) for t in (ht, hc)]

    pp.PPHandler.receive = receive
    pp.PPHandler.broadcast = broadcast
    pp.PPHandler.get_prev_sampled_outputs = previous
    # 确认标记：启动日志里看到这行说明补丁已生效。
    print('GAN_HETERO_PP patch loaded', file=sys.stderr,flush=True)
