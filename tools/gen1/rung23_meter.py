# Diagnostic reference only. No online policy imports this module.
import rung23_diag as diag
from rung23_slots import Slots
import inspect
if __name__=='__main__':
    ns=dict(vars(diag),Probe=Slots)
    for f in (diag.touchfit,diag.direct):
        code=inspect.getsource(f).replace('rung23_ridge','rung23_slotridge').replace('rung23_diag_real','rung23_slotreal').replace('rung23_0_known','rung23_0_slotknown').replace('rung23_0_direct','rung23_0_slotdirect')
        exec(code,ns)
    ns['touchfit']()
    ns['direct'](True)
