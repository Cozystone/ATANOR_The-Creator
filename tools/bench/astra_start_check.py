"""World-only check. PYTHONPATH=. from repo root. Run in a fresh CPU process."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='-1',S5_UNTOLD='1',S5_PRESSALL='1',
                  S5_UNTOLD_DARK='1',S5_HARM='.1',S5_FIX4='1')
import torch
import tools.og3_room as O
O.DEV='cpu'
import tools.s5_room_core as R
from astra_room import make_plan,FLAGS

torch.set_num_threads(2)
args='--phase b --hid 128 --n 256 --sample --asis 1 --near --levmix --levmixonly Untold --vary --lev 5 --untoldturn .5'.split()
for name in FLAGS:
    plan=list(make_plan(28422,name,'A',dict(argv=args,update=2000)))
    assert plan[2][2][-1]=='3000'
n=8192
ar=torch.arange(n)
for side in (5,6,7,8,9,11):
    for mode in ('original','explicit','blind'):
        O.S=side
        g=torch.Generator().manual_seed(9812)
        room=R.make('untold',n,g)
        R.place_free(room,g)
        food=R.S5.due_of(room)
        assert torch.equal(food,(room.val[:,:O.K]==O.GAIN).float().argmax(1))
        pos=room.pos.clone()
        anchor=R.astra_targets(n,28422,side) if mode=='blind' else food if mode=='explicit' else None
        pick=torch.randint(0,len(R.LEVELS)+1,(n,),generator=g)
        for level in range(len(R.LEVELS)):
            a,h=room.pos.clone(),room.head.clone()
            R.near(room,g,level,anchor)
            room.pos=torch.where((pick==level)[:,None],room.pos,a)
            room.head=torch.where(pick==level,room.head,h)
        if mode=='original':
            saved=(room.pos,room.head,g.get_state())
        else:
            assert torch.equal(g.get_state(),saved[2])
            if mode=='explicit':
                assert torch.equal(saved[0],room.pos) and torch.equal(saved[1],room.head)
                continue
        d=room.where[:,:3]+.5-room.pos[:,None]
        near=d.norm(dim=2).argmin(1)==food
        forward=torch.stack([room.head.cos(),room.head.sin()],1)
        pointed=(torch.nn.functional.normalize(d[ar,food])*forward).sum(1)>.965925826
        invalid=room.map[ar,room.pos[:,0].long(),room.pos[:,1].long()]!=O.G.FLOOR
        fallback=(pos==room.pos).all(1)&(pick<len(R.LEVELS))
        print(side,mode,'nearest facing fallback invalid',*[float(x.float().mean()) for x in (near,pointed,fallback,invalid)])
        assert not invalid.any()
        if mode=='blind':
            assert abs(float(near.float().mean())-1/3)<.03
