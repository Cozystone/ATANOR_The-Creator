"""Second cohort. The old controller retains contact timing."""
from organ import Organ
from forks import *
from live import life

class Route(Organ):
    def write(self,y,a):
        if 'simple' not in self.mode:return super().write(y,a)
        c,visible=self.previous
        valid=visible&(y.abs()>.35)
        dist=(self.keys-c[:,None]).square().sum(2)
        dist.masked_fill_(self.owner!=a[:,None],10.)
        best,idx=dist.min(1)
        idx=torch.where(best<.014,idx,self.ptr)
        i=self.i
        self.keys[i,idx]=torch.where(valid[:,None],c,self.keys[i,idx])
        self.owner[i,idx]=torch.where(valid,a,self.owner[i,idx])
        self.weight[i,idx]=torch.where(valid,y,self.weight[i,idx])
        self.ptr=(self.ptr+(valid&(best>=.014)).long())%12

    def score(self,x,lg):
        super().score(x,lg)
        pic=x[:,:480].reshape(-1,3,10,16).flatten(2).transpose(1,2)
        col=torch.arange(160,device=x.device)
        angle=x[:,491:492]*1.571-(col%16-7.5)*.085
        sim=F.normalize(pic,dim=2)@self.keys.transpose(1,2)
        seen=(sim>.996)&(pic.amax(2)>.68)[:,:,None]&(col[None,:,None]>=48)
        # No positive hand command from memory. Suppress only a remembered adverse contact.
        val=self.weight
        pos=(seen&(val[:,None]>.35)).any(2)
        neg=(seen&(val[:,None]<-.35)).any(2)
        cnt=pos.sum(1)
        bearing=(angle*pos).sum(1)/cnt.clamp_min(1)
        bad=((angle.abs()<.25)&neg).sum(1)>=5
        motor=torch.where(bearing.abs()<.24,1,torch.where(bearing>0,2,3))
        proposal=torch.zeros_like(lg)
        a=lg.argmax(1)
        proposal[self.i,motor]=((cnt>=2)&(a!=4)).float()*.85
        avoid=bad&(cnt<2)&((a==4)|(a==1))
        proposal[:,4]-=avoid.float()*.9
        proposal[:,2]+=avoid.float()*.75
        # Body history only breaks close calls on an intervention.
        b=self.f/self.count
        if 'simple' not in self.mode:
            proposal+=(b-b.mean(1,True)).clamp(-.12,.12)*.45*(proposal.abs().sum(1)>0)[:,None]
        return lg+(proposal.roll(1,1) if self.mode.endswith('wrong') else proposal)
if __name__=='__main__':
    import live
    import organ
    organ.Organ=Route
    net=next(models())[2]
    seed=int((dst/'seed2').read_text())
    for spec in sys.argv[1:]:
        mode,_,cut=spec.partition('-')
        rows=[]
        for j in range(4):
            rows.extend(life(net,mode,seed+j,512,cut).tolist())
            print(spec,j,np.mean(rows,0),flush=True)
        (dst/('route_'+spec+'.json')).write_text(json.dumps(rows))
