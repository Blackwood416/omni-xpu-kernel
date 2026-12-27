// SPDX-License-Identifier: MIT
// Register-resident verify / state-only accepted-prefix replay follows Strata:
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// verify_kernels.dp.cpp @3052aef22aea8067b056e9d0ed2332d0d0639ea6.
// Kitchen has contiguous [B,Hv,DK,DV] FP32 state, contiguous GQA groups,
// dtype-rounded gates/SiLU and device {pending,parity}, adapted here explicitly.
#include <ATen/ops/linear.h>
#include <torch/extension.h>
#include <sycl/sycl.hpp>
#include <cmath>
#include "utils.h"

namespace omni_xpu::kitchen {
namespace {
constexpr int D=128, RG=4, RPG=D/RG;
template<typename T> class DeferredConv;
template<typename T> class DeferredGates;
template<typename T> class DeferredSums;
template<typename T> class DeferredDelta;
void ctl_check(const torch::Tensor& ctl,const torch::Tensor& ref,int slot) {
    TORCH_CHECK(ctl.device()==ref.device() && ctl.scalar_type()==at::kInt && ctl.dim()==1
        && (ctl.size(0)==2 || ctl.size(0)==2+3*slot) && ctl.is_contiguous(),
        "ctl must be contiguous XPU int32 [2] or [2+3*slot]");
}
void tensor_check(const torch::Tensor& t,const torch::Tensor& ref,
                  at::ScalarType dtype,at::IntArrayRef shape,const char* label) {
    TORCH_CHECK(t.device()==ref.device() && t.scalar_type()==dtype && t.is_contiguous()
        && t.sizes()==shape,label," shape/device/dtype mismatch");
}

template<typename T>
void conv_launch(torch::Tensor proj,torch::Tensor state,torch::Tensor weight,
    std::optional<torch::Tensor> bias,torch::Tensor prev,torch::Tensor qkv,torch::Tensor ctl,
    int slot,bool tree_ctl) {
    const int B=proj.size(0),S=proj.size(1),C=proj.size(2),W=state.size(2);
    const auto* x=static_cast<const T*>(proj.data_ptr());auto* st=static_cast<T*>(state.data_ptr());
    const auto* w=static_cast<const T*>(weight.data_ptr());const T* b=bias?static_cast<const T*>(bias->data_ptr()):nullptr;
    auto* pb=static_cast<T*>(prev.data_ptr());auto* qb=static_cast<T*>(qkv.data_ptr());const auto* control=ctl.data_ptr<int>();
    auto submit=[&](sycl::handler& cgh) {
        cgh.parallel_for<DeferredConv<T>>(sycl::range<1>(size_t(B)*C),[=](sycl::id<1> it) {
            const int batch=it[0]/C,c=it[0]%C,p=control[1];const int n=control[0];
            if(p<0 || p>1 || n<0 || n>slot) return;
            const int64_t current=int64_t(p)*B*slot*C,previous=int64_t(1-p)*B*slot*C;
            T* history=st+(int64_t(batch)*C+c)*W;
            // Forward traversal is safe: each old source index is >= its destination.
            for(int r=0;r<W;++r) {
                if(n+r<W) {
                    history[r]=history[n+r];
                } else {
                    const int idx=n+r-W;
                    const int src_slot=tree_ctl?control[2+idx]:idx;
                    history[r]=(src_slot>=0 && src_slot<slot)
                        ?pb[previous+(int64_t(batch)*slot+src_slot)*C+c]:T(0.f);
                }
            }
            for(int t=0;t<S;++t) {
                float sum=b?float(b[c]):0.f;
                int cur=t;
                int missing=0;
                for(int d=0;d<=W;++d) {
                    float v;
                    if(d==0) {
                        v=float(x[(int64_t(batch)*S+t)*C+c]);
                    } else {
                        if(cur>=0) cur=tree_ctl?control[2+slot+cur]:(cur-1);
                        if(cur>=0) {
                            v=float(x[(int64_t(batch)*S+cur)*C+c]);
                        } else {
                            ++missing;
                            v=float(history[W-missing]);
                        }
                    }
                    sum+=v*float(w[int64_t(c)*(W+1)+(W-d)]);
                }
                // Kitchen rounds the convolution before applying SiLU.
                const float y=float(T(sum));
                qb[((int64_t(p)*B+batch)*C+c)*slot+t]=T(y/(1.f+sycl::exp(-y)));
            }
            for(int t=0;t<slot;++t) {
                pb[current+(int64_t(batch)*slot+t)*C+c]=t<S?x[(int64_t(batch)*S+t)*C+c]:T(0.f);
                if(t>=S) qb[((int64_t(p)*B+batch)*C+c)*slot+t]=T(0.f);
            }
        });
    };
    utils::submit_kernel(submit,proj.device(),"kitchen_deferred_conv");
}

template<typename T>
torch::Tensor delta_launch(torch::Tensor x,torch::Tensor wa,torch::Tensor wb,
    torch::Tensor dt,torch::Tensor gd,torch::Tensor state,int HK,double scale,
    torch::Tensor z,torch::Tensor nw,double eps,torch::Tensor qkv,
    torch::Tensor gates,torch::Tensor sums,torch::Tensor ctl,int slot,bool tree_ctl) {
    const int B=x.size(0),S=x.size(1),HV=state.size(1),C=qkv.size(2),KD=HK*D;
    // Project once per row/head with the existing XPU GEMM, preserving its
    // BF16/FP16 output rounding. No repeated projection for every value lane.
    auto a=at::linear(x,wa),b=at::linear(x,wb);
    const auto* ap=static_cast<const T*>(a.data_ptr());const auto* bp=static_cast<const T*>(b.data_ptr());
    const auto* qp=static_cast<const T*>(qkv.data_ptr());const auto* zp=static_cast<const T*>(z.data_ptr());
    const auto* np=static_cast<const T*>(nw.data_ptr());const auto* dp=dt.data_ptr<float>();const auto* gp=gd.data_ptr<float>();
    auto* gatesp=gates.data_ptr<float>();auto* sumsp=sums.data_ptr<float>();auto* sp=state.data_ptr<float>();
    const auto* control=ctl.data_ptr<int>();auto output=torch::empty({B,S,HV,D},x.options());
    auto* out=static_cast<T*>(output.data_ptr());const float sc=scale,epsilon=eps;
    auto prepare=[&](sycl::handler& cgh) {
        cgh.parallel_for<DeferredGates<T>>(sycl::range<1>(size_t(B)*slot*HV),[=](sycl::id<1> it) {
            const int h=it[0]%HV,t=it[0]/HV%slot,batch=it[0]/(HV*slot),p=control[1];
            if(p<0 || p>1) return;
            const int64_t dst=((int64_t(p)*B+batch)*slot+t)*HV+h;
            float decay=0,beta=0;
            if(t<S) {
                const int64_t src=(int64_t(batch)*S+t)*HV+h;
                const float av=float(ap[src])+dp[h],bv=float(bp[src]);
                const float softplus=av>20.f?av:sycl::log(1.f+sycl::exp(av));
                decay=sycl::exp(gp[h]*softplus);beta=float(T(1.f/(1.f+sycl::exp(-bv))));
            }
            gatesp[dst*2]=decay;gatesp[dst*2+1]=beta;
        });
    };
    utils::submit_kernel(prepare,x.device(),"kitchen_deferred_gates");
    auto norm=[&](sycl::handler& cgh) {
        cgh.parallel_for<DeferredSums<T>>(sycl::range<1>(size_t(B)*slot*HK),[=](sycl::id<1> it) {
            const int h=it[0]%HK,t=it[0]/HK%slot,batch=it[0]/(HK*slot),p=control[1];
            if(p<0 || p>1) return;
            float qs=0,ks=0;
            if(t<S) for(int d=0;d<D;++d) {
                const int64_t base=(int64_t(p)*B+batch)*C*slot+(h*D+d)*slot+t;
                const float q=float(qp[base]),k=float(qp[base+KD*slot]);qs+=q*q;ks+=k*k;
            }
            const int64_t dst=((int64_t(p)*B+batch)*slot+t)*HK+h;
            sumsp[dst*2]=qs;sumsp[dst*2+1]=ks;
        });
    };
    utils::submit_kernel(norm,x.device(),"kitchen_deferred_sums");
    auto recurrent=[&](sycl::handler& cgh) {
        sycl::local_accessor<float,2> qk(sycl::range<2>(2,D),cgh),red(sycl::range<2>(RG,D),cgh);
        sycl::local_accessor<float,1> square(D,cgh);
        cgh.parallel_for<DeferredDelta<T>>(sycl::nd_range<1>(size_t(B)*HV*RG*D,RG*D),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int head=it.get_group(0)%HV,batch=it.get_group(0)/HV;
                const int col=it.get_local_id(0)%D,rg=it.get_local_id(0)/D,kh=head/(HV/HK);
                const int p=control[1],pending=control[0];
                if(p<0 || p>1 || pending<0 || pending>slot) return;
                const int64_t base=((int64_t(batch)*HV+head)*D+rg*RPG)*D+col;
                float st[RPG];for(int r=0;r<RPG;++r) st[r]=sp[base+r*D];
                // One register-resident state serves both previous accepted
                // replay and current verify program (chain or tree); commit only marked rows.
                for(int phase=0;phase<2;++phase) {
                    const int parity=phase?p:1-p,count=phase?S:pending;
                    for(int e=0;e<count;++e) {
                        int t;
                        bool commit;
                        if(!phase) {
                            t=tree_ctl?control[2+e]:e;
                            commit=true;
                        } else {
                            const int entry=tree_ctl?control[2+2*slot+e]:(e|32);
                            t=entry&15;
                            commit=(entry&32)!=0;
                        }
                        const bool valid=(t>=0 && t<slot);
                        const int64_t qbbase=(int64_t(parity)*B+batch)*C*slot;
                        const int64_t ss=((int64_t(parity)*B+batch)*slot+t)*HK+kh;
                        if(rg==0) {
                            if(valid) {
                                const float qi=1.f/sycl::fmax(sycl::sqrt(sumsp[ss*2]),1e-12f);
                                const float ki=1.f/sycl::fmax(sycl::sqrt(sumsp[ss*2+1]),1e-12f);
                                qk[0][col]=phase?float(qp[qbbase+(kh*D+col)*slot+t])*qi*sc:0.f;
                                qk[1][col]=float(qp[qbbase+(KD+kh*D+col)*slot+t])*ki;
                            } else {
                                qk[0][col]=0.f;
                                qk[1][col]=0.f;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        const int64_t gate=((int64_t(parity)*B+batch)*slot+t)*HV+head;
                        const float decay=valid?gatesp[gate*2]:1.f;
                        const float beta=valid?gatesp[gate*2+1]:0.f;
                        float memory=0.f;
                        for(int r=0;r<RPG;++r) memory+=(st[r]*decay)*qk[1][rg*RPG+r];
                        red[rg][col]=memory;it.barrier(sycl::access::fence_space::local_space);
                        const float kv=red[0][col]+red[1][col]+red[2][col]+red[3][col];
                        const float value=valid?float(qp[qbbase+(2*KD+head*D+col)*slot+t]):0.f;
                        const float delta=(value-kv)*beta;float result=0.f;
                        for(int r=0;r<RPG;++r) {
                            const float next_s=st[r]*decay+qk[1][rg*RPG+r]*delta;
                            if(commit && valid) st[r]=next_s;
                            if(phase) result+=next_s*qk[0][rg*RPG+r];
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        if(phase) {
                            red[rg][col]=result;it.barrier(sycl::access::fence_space::local_space);
                            const float raw=float(T(red[0][col]+red[1][col]+red[2][col]+red[3][col]));
                            if(rg==0) square[col]=raw*raw;
                            it.barrier(sycl::access::fence_space::local_space);
                            for(int stride=D/2;stride>0;stride/=2) {
                                if(rg==0 && col<stride) square[col]+=square[col+stride];
                                it.barrier(sycl::access::fence_space::local_space);
                            }
                            if(rg==0 && valid) {
                                const int64_t dst=((int64_t(batch)*S+t)*HV+head)*D+col;
                                const float normed=float(T(raw*sycl::rsqrt(square[0]/D+epsilon)*float(np[col])));
                                const float zz=float(zp[dst]),gate_z=float(T(zz/(1.f+sycl::exp(-zz))));
                                out[dst]=T(normed*gate_z);
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if(!phase && pending>0) for(int r=0;r<RPG;++r) sp[base+r*D]=st[r];
                }
            });
    };
    utils::submit_kernel(recurrent,x.device(),"kitchen_deferred_replay_verify");
    return output;
}
}

void deltanet_conv_deferred(torch::Tensor proj,torch::Tensor state,torch::Tensor weight,
    std::optional<torch::Tensor> bias,torch::Tensor proj_buf,torch::Tensor qkv_buf,torch::Tensor ctl) {
    TORCH_CHECK(proj_buf.dim()==4 && (proj_buf.size(2)==8 || proj_buf.size(2)==16),
        "proj_buf must be [2,B,slot,C] with slot in {8,16}");
    const int slot=proj_buf.size(2);
    TORCH_CHECK(proj.device().is_xpu() && proj.dim()==3 && proj.is_contiguous()
        && proj.size(0)>0 && proj.size(1)>0 && proj.size(1)<=slot && proj.size(2)>0,
        "deferred conv requires XPU [B,S,C], 1<=S<=slot");
    const int B=proj.size(0),C=proj.size(2);
    TORCH_CHECK(state.dim()==3 && state.size(0)==B && state.size(1)==C,"conv state must be [B,C,KS-1]");
    tensor_check(state,proj,proj.scalar_type(),state.sizes(),"conv_state");
    TORCH_CHECK(weight.numel()==C*(state.size(2)+1) && weight.device()==proj.device()
        && weight.scalar_type()==proj.scalar_type() && weight.is_contiguous(),"conv weight mismatch");
    if(bias) tensor_check(*bias,proj,proj.scalar_type(),{C},"conv bias");
    tensor_check(proj_buf,proj,proj.scalar_type(),{2,B,slot,C},"proj buffer");
    tensor_check(qkv_buf,proj,proj.scalar_type(),{2,B,C,slot},"qkv buffer");ctl_check(ctl,proj,slot);
    const bool tree_ctl=(ctl.size(0)==2+3*slot);
    if(proj.scalar_type()==at::kBFloat16) conv_launch<sycl::ext::oneapi::bfloat16>(proj,state,weight,bias,proj_buf,qkv_buf,ctl,slot,tree_ctl);
    else if(proj.scalar_type()==at::kHalf) conv_launch<sycl::half>(proj,state,weight,bias,proj_buf,qkv_buf,ctl,slot,tree_ctl);
    else if(proj.scalar_type()==at::kFloat) conv_launch<float>(proj,state,weight,bias,proj_buf,qkv_buf,ctl,slot,tree_ctl);
    else TORCH_CHECK(false,"deferred conv requires BF16/FP16/FP32");
}

torch::Tensor gated_delta_decode_deferred(torch::Tensor x,torch::Tensor wa,torch::Tensor wb,
    torch::Tensor dt,torch::Tensor gd,torch::Tensor state,int64_t key_dim,int64_t hk,double scale,
    torch::Tensor z,torch::Tensor nw,double eps,torch::Tensor qkv,torch::Tensor gates,torch::Tensor sums,torch::Tensor ctl) {
    TORCH_CHECK(qkv.dim()==4 && (qkv.size(3)==8 || qkv.size(3)==16),
        "qkv_buf must be [2,B,C,slot] with slot in {8,16}");
    const int slot=qkv.size(3);
    TORCH_CHECK(x.device().is_xpu() && x.dim()==3 && x.is_contiguous() && x.size(0)>0
        && x.size(1)>0 && x.size(1)<=slot && x.size(2)>0,"deferred GDN requires XPU [B,S,HD], 1<=S<=slot");
    TORCH_CHECK(state.dim()==4 && state.size(1)>0 && state.size(2)==D && state.size(3)==D
        && hk>0 && state.size(1)%hk==0 && key_dim==hk*D,"deferred GDN requires DK=DV=128 and valid head groups");
    const int B=x.size(0),S=x.size(1),HV=state.size(1),C=2*key_dim+HV*D;
    tensor_check(state,x,at::kFloat,{B,HV,D,D},"FP32 state");
    tensor_check(wa,x,x.scalar_type(),{HV,x.size(2)},"w_a");tensor_check(wb,x,x.scalar_type(),wa.sizes(),"w_b");
    tensor_check(dt,x,at::kFloat,{HV},"dt_bias");tensor_check(gd,x,at::kFloat,{HV},"g_decay");
    tensor_check(z,x,x.scalar_type(),{B,S,HV*D},"z");tensor_check(nw,x,x.scalar_type(),{D},"norm weight");
    tensor_check(qkv,x,x.scalar_type(),{2,B,C,slot},"qkv buffer");
    tensor_check(gates,x,at::kFloat,{2,B,slot,HV,2},"gates buffer");
    tensor_check(sums,x,at::kFloat,{2,B,slot,hk,2},"sumsq buffer");ctl_check(ctl,x,slot);
    TORCH_CHECK(std::isfinite(scale) && std::isfinite(eps) && eps>=0,"invalid deferred scale/eps");
    const bool tree_ctl=(ctl.size(0)==2+3*slot);
    if(x.scalar_type()==at::kBFloat16) return delta_launch<sycl::ext::oneapi::bfloat16>(x,wa,wb,dt,gd,state,hk,scale,z,nw,eps,qkv,gates,sums,ctl,slot,tree_ctl);
    if(x.scalar_type()==at::kHalf) return delta_launch<sycl::half>(x,wa,wb,dt,gd,state,hk,scale,z,nw,eps,qkv,gates,sums,ctl,slot,tree_ctl);
    TORCH_CHECK(x.scalar_type()==at::kFloat,"deferred GDN requires BF16/FP16/FP32");
    return delta_launch<float>(x,wa,wb,dt,gd,state,hk,scale,z,nw,eps,qkv,gates,sums,ctl,slot,tree_ctl);
}
}
