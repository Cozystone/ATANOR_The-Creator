"""Reverse only the sign passed to the plastic basis at read time."""
import credit4 as C
original=C.model
def invert(net,file):
    m=original(net,file)
    write=m.write
    m.write=lambda d,v,age:write(d,-v,age)
    return m
if __name__=='__main__':
    C.model=invert
    C.test('full-invert')
