"""Additional mechanism control. A learned key receives the previous surprise."""
import organ
from route import Route
from forks import *
from live import life
class Lag(Route):
    def write(self,y,a):
        valid=self.previous[1]&(y.abs()>.35)
        if not hasattr(self,'prior'):self.prior=torch.zeros_like(y)
        super().write(torch.where(valid,self.prior,torch.zeros_like(y)),a)
        self.prior=torch.where(valid,y,self.prior)

if __name__=='__main__':
    organ.Organ=Lag
    net=next(models())[2]
    seed=int((dst/'seed2').read_text())
    rows=[]
    for j in range(4):
        rows.extend(life(net,'lag',seed+j,512).tolist())
        print(j,np.mean(rows,0),flush=True)
    (dst/'route_lag.json').write_text(json.dumps(rows))
