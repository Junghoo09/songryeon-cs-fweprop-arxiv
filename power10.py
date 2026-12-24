"""Conditional chip model for H1, not measured end-to-end silicon.
Units pJ, mm2, seconds. Inputs, anchors and exclusions in ENERGY_R10.md.
"""
import math,json,itertools
from pathlib import Path
N=3*16*64
F=20e6
# ADC pJ/fs, sample/s, area, DAC pJ/fs, rate, DAC assumed area, read, write
specs={
 'optimistic':(82e6/20e6,20e6,.053,692e9/32e9,32e9,.02,.0176,.0176),
 'base':(820e6/130e6,130e6,.013,692e9/32e9,32e9,.05,.650,.484),
 'conservative':(1e9/50e6,50e6,.05,188e9/2.9e9,2.9e9,.2,6.72,6.72)}
def run():
    rows=[]
    waves=json.loads(Path('spice10.json').read_text())
    clk=(waves[0]['clock_W']+waves[0]['extra_clock_W'])*1e12/F
    for adc_case,sram_case,a,ped,fanin in itertools.product(specs,specs,[.995,.9951,.999,.9999],[100,500],[1,4,16,64,256]):
        adc,fa,aa,dac,fd,ad,*_=specs[adc_case]
        er,ew=specs[sram_case][-2:]
        # residual error ceiling 1mV; minimum duty for ideal periodic recalibration
        step=ped*.02+.5
        bound=step/(1-a)
        interval=None if bound<=1000 else math.floor(math.log1p(-1000/bound)/math.log(a))
        refresh=0 if interval is None else N/interval
        io=N/fanin
        # common storage for codebook, readout, feedback, gates
        words=64*64+256+256+256+2
        common=(82+512/279)*er+258/279*ew+512*.5/279+20+1e-3/F*1e12
        # H1 read-modify-write, two MAC equivalents and additional control
        digital=common+N*(er+ew+2*.5+.02)
        core=N*(clk+.1*1.2**2+.01+.05)
        bridge=(io+refresh)*(adc+dac+er+ew+.05)
        mixed=common+core+bridge
        saving=digital-common-core
        maxpairs=saving/(adc+dac+er+ew+.05)-refresh
        # time-interleaved steady throughput, rounded up to whole converter units
        na=math.ceil((io+refresh)*F/fa)
        nd=math.ceil((io+refresh)*F/fd)
        shared_area=words*16*.028/32768+.1
        mixed_area=shared_area+N*(200+40)*1e-6+na*aa+nd*ad
        digital_area=shared_area+N*16*.028/32768+math.ceil(2*N*F/500e6)*.002
        rows.append(dict(adc_dac=adc_case,sram=sram_case,a=a,ped_uV=ped,sharing=fanin,
                         dc_limit_uV=bound,refresh_every=interval,refresh_pairs=refresh,common_pJ=common,
                         core_pJ=core,bridge_pJ=bridge,mixed_pJ=mixed,digital_pJ=digital,
                         mixed_W=mixed*1e-12*F,digital_W=digital*1e-12*F,
                         digital_over_mixed=digital/mixed,required_sharing_gt=N/maxpairs if maxpairs>0 else None,
                         ADCs=na,DACs=nd,mixed_mm2=mixed_area,digital_mm2=digital_area))
    assert len(rows)==360
    return rows
if __name__=='__main__':
    Path('power10.json').write_text(json.dumps(run(),indent=1))
