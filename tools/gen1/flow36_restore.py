"""Evaluation-only restorations of the existing zero-extra-pass reference."""
from flow36 import *
for tag in sys.argv[1:]:
    net,_,_,code=begin()
    trained=torch.load(cache/'far35'/f'{tag}.pt',map_location='cpu',weights_only=True)['model']
    original={k:v.cpu().clone() for k,v in net.state_dict().items()}
    for part in ('far','mem32','cell','pre'):
        net.load_state_dict({k:original[k] if k.startswith(part+'.') else v for k,v in trained.items()})
        net.eval()
        blocks,end,alive=long36(net,code)
        np.savez_compressed(dst/f'flow36_restore{tag}_{part}.npz',blocks=blocks,alive=alive)
        print(tag,part,end.mean(),flush=True)
