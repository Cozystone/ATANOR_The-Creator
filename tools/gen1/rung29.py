"""L = K with just the gate refitted on actual automatic memories."""
import rung28 as prior
from rung28 import *
@torch.no_grad()
def replay(v,u,net,g):
    bank=Auto(512,Slots(net,512,g).slow,0);bank.literal=True
    keys=v[:,:,128:144].to(M.DEV).float();y=u[:,:,1].to(M.DEV)
    out=[]
    for t in range(384):
        q=keys[:,t]
        out.append(bank.read(q))
        bank.write(q,None,y[:,t])
    return torch.stack(out,1).flatten(2).cpu()
def train(s):
    src=inspect.getsource(E.train).replace("r=base(","r=raw(")
    src=src.replace("for x,t,a in zip(","mem=replay(v,u,net,g)\n            for m,x,t,a in zip(mem[al].split(4096),").replace("x[:,144:208]","m.to(M.DEV)")
    ns=globals().copy();exec(src,ns)
    result=ns['train'](s-6)
    (dst/f'rung29_fit{s}.json').write_text(json.dumps(result,indent=1))
def actor(tag,b,other=False):
    if not tag.startswith('L'):return prior.actor(tag,b,other)
    def learned(s):return json.loads((dst/f'rung29_fit{s}.json').read_text())['threshold']
    return factory(prior.actor,gate=learned)('K'+tag[1],b,other)
def life(tag,b,switched):
    src=inspect.getsource(prior.live).replace('28100000','29100000').replace('rung28_live','rung29_live')
    ns=globals().copy();exec(src,ns);ns['live'](tag,b,switched)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t.startswith('fit'):train(int(t[-1]))
        else:life(t[:-2],int(t[-2]),int(t[-1]))
