import os,glob,json
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch as t
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from thermal11 import wait_safe
from pathlib import Path

class Packed(nn.Module):
    def __init__(self,dim):
        super().__init__();self.in_features=dim
    def forward(self,x):
        a=x.reshape(-1,x.shape[-1]).contiguous()
        if len(a)>=192:
            w=t.ops._C.awq_dequantize(self.qweight,self.scales,self.qzeros,0,0,0)
            z=a@w
        else:z=t.ops._C.awq_gemm(a,self.qweight,self.scales,self.qzeros,8)
        return z.reshape(*x.shape[:-1],-1)
def awq(path):
    from accelerate import init_empty_weights
    from safetensors import safe_open
    t.ops.load_library('.git/ops/vllm/_C.abi3.so')
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    assert cfg.quantization_config['group_size']==128 and cfg.quantization_config['version']=='gemm'
    del cfg.quantization_config
    cfg.dtype=t.float16
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(cfg,dtype=t.float16,attn_implementation='sdpa')
    mapping=json.load(open(path/'model.safetensors.index.json'))['weight_map']
    for key in mapping:
        if not key.endswith('.qweight'):continue
        root,name=key.rsplit('.',1)[0].rsplit('.',1)
        parent=model.get_submodule(root)
        setattr(parent,name,Packed(getattr(parent,name).in_features))
    for fn in sorted(set(mapping.values())):
        with safe_open(path/fn,framework='pt',device='cpu') as f:
            for key in f.keys():
                layer,name=key.rsplit('.',1)
                mod=model.get_submodule(layer);x=f.get_tensor(key)
                x=x.to('cuda',dtype=t.float16 if x.is_floating_point() else x.dtype)
                if isinstance(mod,Packed):mod.register_buffer(name,x)
                else:setattr(mod,name,nn.Parameter(x,requires_grad=False))
    assert not any(x.is_meta for x in model.parameters())
    return model.to('cuda')

PARSER="""You extract one state operation from ONLY this utterance. Return exactly OP|slot|value on one line, no quotes or commentary.
OP=SET (personal fact, correction, request to remember), ASK (question about stored personal fact), DELETE (forget), NOISE (unrelated, someone else, quote).
slot=name (name or callsign), drink, color, plan (destination or appointment), rule (response rule), like (preference), task, other, last (unspecified correction).
Keep the shortest exact value alone in original language, remove Korean particles and endings. After cancellation extract the NEW value. No value for ASK or DELETE. For NOISE extract a distractor if present.
내 호칭은 별이야 -> SET|name|별
친구 이름은 준이야 -> NOISE|name|준
아까 건 취소하고 루루로 바꿔 -> SET|last|루루
내일 어디 가지? -> ASK|plan|
My preferred drink is tea. -> SET|drink|tea
비가 온다 -> NOISE|other|"""
ANSWER='Answer the user directly and briefly in their language. For a fact, calculation or recall question, output only the answer with no explanation. If a personal fact is unknown say 모름. Never invent personal details.'
class Frozen:
    def __init__(self,size):
        self.size=size;self.clear()
        path=next((Path.home()/'.cache/huggingface/hub'/('models--Qwen--Qwen3-'+size)/'snapshots').iterdir())
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        if size=='32B-AWQ':m=awq(path)
        else:
            extra={}
            if size=='14B':
                from transformers import BitsAndBytesConfig
                extra['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=t.bfloat16)
            m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=t.bfloat16,device_map={'':'cuda:0'},**extra)
        self.model=m.eval().requires_grad_(False)
        self.end={self.tok.eos_token_id,self.tok.convert_tokens_to_ids('<|im_end|>')}
    def clear(self):self.kv=None
    def empty(self):return self.kv is None
    @t.inference_mode()
    def gen(self,system,text,limit,keep=False):
        wait_safe()
        if keep and self.kv is not None and self.kv.get_seq_length()>1000:self.clear()
        msgs=[dict(role='user',content=text)]
        if not keep or self.kv is None:msgs.insert(0,dict(role='system',content=system))
        ids=self.tok.apply_chat_template(msgs,add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=True)['input_ids'].cuda()
        cache=self.kv if keep else None
        answer=[]
        for i in range(limit):
            if i%8==0:wait_safe()
            o=self.model(input_ids=ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=o.past_key_values
            ids=o.logits[:,-1].argmax(-1,keepdim=True)
            n=int(ids[0,0])
            if n in self.end:break
            answer.append(n)
        if keep:
            self.kv=self.model(input_ids=t.tensor([[self.tok.convert_tokens_to_ids('<|im_end|>'),198]],device='cuda'),past_key_values=cache,use_cache=True,logits_to_keep=1).past_key_values
        return self.tok.decode(answer,skip_special_tokens=True).strip()
    def parse(self,text):
        line=self.gen(PARSER,text,38).split('\n')[0]
        op,k,v=(line+'||').split('|')[:3]
        op=op.strip().upper()
        if op not in ['ASK','SET','DELETE','NOISE']:return ('NOISE','other','')
        return op,k.strip().lower(),v.strip().strip('".')
    def answer(self,q,keep=False,limit=18):
        return self.gen(ANSWER,q,limit,keep)

