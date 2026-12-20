from rear2 import birth, M, World, torch,np,dst,sys
from resume601 import cache
@torch.no_grad()
def collect(net,seed,n=512):
    w=World(n,seed);rows=[]
    def beat(b):
        rows.append(torch.cat([b.x,b.h,b.lg,b.a[:,None],b.felt[:,None],b.al[:,None]],1))
    M.roll(net,w,beat=beat);w.pool.shutdown()
    z=torch.stack(rows,1).cpu()
    assert z.shape[2]==637,z.shape
    torch.save(z,cache/f'joint4_{seed}.pt')
    print(seed,z.shape,w.alive.sum().item(),flush=True)
if __name__=='__main__':
    cache.mkdir(exist_ok=True)
    net=birth()
    for s in map(int,sys.argv[1:]):collect(net,s)
