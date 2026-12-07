#include <cublasLt.h>
#include <cuda_runtime_api.h>
#include <vector>
#include <cstdio>

struct Plan {
  cublasLtHandle_t handle{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{},b{},c{};
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  size_t workspace_bytes;
};
static thread_local char last_error[256];
static thread_local int reduction_mask=-1;
extern "C" void lt_set_reduction_mask(int value){reduction_mask=value;}
static bool ok(cublasStatus_t code,const char* where){
  if(code==CUBLAS_STATUS_SUCCESS)return true;
  snprintf(last_error,sizeof(last_error),"%s: cublas status %d",where,(int)code);
  return false;
}
extern "C" const char* lt_error(){return last_error;}
extern "C" void lt_destroy(void* ptr){
  auto* p=(Plan*)ptr;if(!p)return;
  if(p->a)cublasLtMatrixLayoutDestroy(p->a);
  if(p->b)cublasLtMatrixLayoutDestroy(p->b);
  if(p->c)cublasLtMatrixLayoutDestroy(p->c);
  if(p->op)cublasLtMatmulDescDestroy(p->op);
  if(p->handle)cublasLtDestroy(p->handle);
  delete p;
}
extern "C" void* lt_create(int m,int n,int k,int column_weight,
                            size_t workspace_bytes,int max_algorithms){
  auto* p=new Plan();p->workspace_bytes=workspace_bytes;
  if(!ok(cublasLtCreate(&p->handle),"create"))goto fail;
  if(!ok(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"op"))goto fail;
  {
    // Column-major Y^T[N,M] = op(W)[N,K] * X^T[K,M].
    cublasOperation_t trans=column_weight?CUBLAS_OP_N:CUBLAS_OP_T;
    if(!ok(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)),"trans"))goto fail;
    if(!ok(cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,
        column_weight?n:k,column_weight?k:n,column_weight?n:k),"a"))goto fail;
    if(!ok(cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,k,m,k),"b"))goto fail;
    if(!ok(cublasLtMatrixLayoutCreate(&p->c,CUDA_R_16BF,n,m,n),"c"))goto fail;
    cublasLtMatmulPreference_t pref{};
    if(!ok(cublasLtMatmulPreferenceCreate(&pref),"pref"))goto fail;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                      &workspace_bytes,sizeof(workspace_bytes));
    if(reduction_mask>=0){
      uint32_t mask=(uint32_t)reduction_mask;
      cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                         &mask,sizeof(mask));
    }
    p->algorithms.resize(max_algorithms);int count=0;
    auto code=cublasLtMatmulAlgoGetHeuristic(p->handle,p->op,p->a,p->b,p->c,p->c,
                                           pref,max_algorithms,p->algorithms.data(),&count);
    cublasLtMatmulPreferenceDestroy(pref);
    if(!ok(code,"heuristics"))goto fail;
    p->algorithms.resize(count);
  }
  return p;
fail:lt_destroy(p);return nullptr;
}
extern "C" int lt_count(void* ptr){return (int)((Plan*)ptr)->algorithms.size();}
extern "C" int lt_algorithm_id(void* ptr,int i){
  auto* p=(Plan*)ptr;int id=-1;size_t size=0;
  cublasLtMatmulAlgoConfigGetAttribute(&p->algorithms[i].algo,CUBLASLT_ALGO_CONFIG_ID,
                                     &id,sizeof(id),&size);
  return id;
}
extern "C" size_t lt_workspace_required(void* ptr,int i){return ((Plan*)ptr)->algorithms[i].workspaceSize;}
extern "C" int lt_details(void* ptr,int i,int* values){
  auto* p=(Plan*)ptr;
  const cublasLtMatmulAlgoConfigAttributes_t attributes[]={
    CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,
    CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
    CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_STAGES_ID};
  for(int j=0;j<7;j++){
    values[j]=-1;size_t bytes=0;
    cublasLtMatmulAlgoConfigGetAttribute(&p->algorithms[i].algo,attributes[j],
                                        &values[j],sizeof(int),&bytes);
  }
  return 7;
}
extern "C" int lt_run(void* ptr,int i,void* x,void* w,void* residual,void* output,
                        void* workspace,void* stream,int add_residual){
  auto* p=(Plan*)ptr;if(i<0||i>=(int)p->algorithms.size())return -1;
  float alpha=1.f,beta=add_residual?1.f:0.f;
  auto result=cublasLtMatmul(p->handle,p->op,&alpha,w,p->a,x,p->b,&beta,
      add_residual?residual:output,p->c,output,p->c,&p->algorithms[i].algo,
      workspace,p->workspace_bytes,(cudaStream_t)stream);
  if(!ok(result,"matmul"))return (int)result;
  return 0;
}
