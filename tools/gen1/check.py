"""Check each law and independence from cosmetic recoloring, outside the organism."""
from assay import TestRoom,M,torch,verify

def main():
    verify()
    for law in ('place','time','order'):
        w=TestRoom(64,8123499,law,0)
        try:
            expected=torch.arange(3,device=M.DEV)[None].expand(64,3)
            v=w.roles().clone()
            w.col=w.col.flip(1)
            assert torch.equal(v,w.roles())
            if law=='place':
                assert torch.equal(v.sort(1).values,expected)
                w.box=w.box.roll(1,1)
                assert torch.equal(w.roles(),v.roll(1,1))
            elif law=='time':
                for dt in (12,24,36):
                    w.t=dt
                    assert torch.equal(w.roles(),(v+dt//12)%3)
            else:
                for j in range(9):
                    w.previous.fill_(j)
                    assert torch.equal(w.roles(),w.map[:,j,None].expand(-1,3))
                assert torch.equal(w.map.sort(1).values,expected.repeat_interleave(3,1))
            print(law,'pass')
        finally:
            w.pool.shutdown()
if __name__=='__main__':main()
