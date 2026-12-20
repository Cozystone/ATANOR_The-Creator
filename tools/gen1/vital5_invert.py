"""Change outcome interpretation on an in-memory copy only."""
import vital5_check as v
original=v.model
def invert(net,path):
    m=original(net,path)
    write=m.write
    m.write=lambda d,o,t:write(d,-o,t)
    return m
if __name__=='__main__':
    import inspect
    v.model=invert
    src=inspect.getsource(v.check).replace("p={'teacher'", "p={'invert':'on','teacher'")
    ns=dict(vars(v))
    exec(src,ns)
    ns['check']('invert')
