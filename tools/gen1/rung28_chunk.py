"""Bound peak device allocations for the same grids on a frequently open gate."""
from rung28 import *
def split_source(text):
    text=text.replace("[:,:,480]", "[:,:,480].contiguous()")
    i=text.index('            al=u')
    j=text.index('    cuts=',i)
    import textwrap
    return text[:i]+'            for v,u in zip(v.split(64),u.split(64)):\n'+textwrap.indent(text[i:j],'    ')+text[j:]
ns=globals().copy()
src=inspect.getsource(fit).replace("f=factory(old27.fitwrite.__wrapped__,base=read,threshold=gate)(2)","""env=dict(globals(),base=read,threshold=gate)
        exec(split_source(inspect.getsource(old27.fitwrite)),env)
        f=env['fitwrite'](2)
        torch.cuda.empty_cache()""").replace('exec(src,ns)','exec(split_source(src),ns)')
exec(src,ns)
if __name__=='__main__':ns['fit'](8)

