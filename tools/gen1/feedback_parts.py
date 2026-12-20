"""Evaluation-only substitutions on an in-memory copy. No file edits to Learner."""
import inspect,textwrap,types
def instrument(g,mode):
    assert mode in ('center','motor','force','amplitude','gainonly')
    src=textwrap.dedent(inspect.getsource(g.score))
    old='target=bearing0-.35*self.center[:,None]'
    assert src.count(old)==1
    src=src.replace(old,old+'*(val<=0)')
    patch="""
    pos=(match&(val[:,None]>.35)).any(2)
    cnt=pos.sum(1)
    angle=(bearing*pos).sum(1)/cnt.clamp_min(1)
    motor=torch.where(angle.abs()<.24,1,torch.where(angle>0,2,3))
    proposal=torch.zeros_like(change)
    amp=change.amax(1) if probe=='motor' else .85*((cnt>=2)&(lg.argmax(1)!=4)).float()
    if probe in ('amplitude','gainonly'):
        amp=.85*(change.amax(1)>0).float()
        if probe=='gainonly':motor=change.argmax(1)
    proposal[self.i,motor]=amp
    change=torch.where((cnt>0)[:,None],proposal,change)
"""
    if mode!='center':
        assert src.count('    return lg+change')==1
        src=src.replace('    return lg+change',patch+'    return lg+change')
    env=dict(g.score.__globals__,probe=mode)
    exec(compile(src,'<evaluation copy>','exec'),env)
    g.score=types.MethodType(env['score'],g)
