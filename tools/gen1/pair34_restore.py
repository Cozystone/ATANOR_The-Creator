"""Diagnostic module substitution only, with no fitting or snapshot selection."""
from pair34 import *
@torch.no_grad()
def run(tag):
    net,_,_,code=begin()
    k=json.loads((dst/f'world32_train{tag[1]}.json').read_text())[-1]['step']
    snap=lambda j:torch.load(folder/f'{tag}_{j}.pt',map_location=M.DEV,weights_only=True)
    before=snap(k-10);after=snap(k)
    results={}
    for key in ('all','none','cell','pre','far','mem32'):
        net.load_state_dict({name:(before[name] if key=='all' or name.split('.')[0]==key else v) for name,v in after.items()})
        net.eval()
        w=W.World(128,32004000)
        try:
            sw.play(w,Agent(net,128,code),384)
            results[key]=w.alive.cpu().numpy()
        finally:w.pool.shutdown()
        print(tag,key,results[key].mean(),flush=True)
    np.savez_compressed(dst/f'pair34_restore{tag}.npz',**results)
if __name__=='__main__':
    for tag in ['A1','A3','A4']:run(tag)
