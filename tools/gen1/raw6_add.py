from raw6_graph import *
from raw6 import dev
class Additive(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.layers=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(1,16),torch.nn.Tanh(),torch.nn.Linear(16,2)) for _ in range(2)])
    def forward(s,z):
        q=sum(m(z[...,k:k+1]) for k,m in enumerate(s.layers))
        return torch.where(z[...,2:3]>0,q[...,:1],q[...,1:])
def train():
    import raw6_graph
    text=inspect.getsource(raw6_graph.build).replace('v[:,0].mean()', 'v[:,0].median()').replace("f'd{span}.pt'","f'a{span}.pt'")
    extra="""    src=src[:src.index('    predictor=')]+ '''    predictor=Additive().to(M.DEV)
'''+src[src.index('    opt=torch.optim.AdamW'):]
    src=src.replace('range(300)','range(800)').replace('range(1,3001)','range(1,2401)')
    """
    text=text.replace('    ns=dict(vars(raw6),embed=embed)',extra+'ns=dict(vars(raw6),embed=embed,Additive=Additive)')
    ns=dict(globals())
    exec(text,ns);ns['build']()
if __name__=='__main__':train()
