import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from preprocessing import FIG,RES,COLS,A,B

plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                     'grid.alpha':.18,'font.size':10,'axes.titleweight':'bold',
                     'axes.prop_cycle':plt.cycler(color=['#153654','#00867b','#c45429','#75869b'])})


def save(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)


def describe(df):
    df[COLS].describe().T.to_csv(RES/'statistics.csv',index_label='variable')
    for name,pairs,title in [
        ('01_trends',[(COLS[0],'temp_ma'),(COLS[1],'soil_ma')],'Simulated readings and trailing averages'),
        ('02_denoising',[(COLS[0],'temp_ma'),(COLS[1],'soil_ma')],'First 48 hours of the simulation'),
        ('03_normalization',[('temp_01',),('soil_01',)],'Normalized temperature and soil moisture')]:
        part = df.iloc[:96] if name.startswith('02') else df
        fig,axes = plt.subplots(2,1,figsize=(10,5.5),sharex=True)
        fig.suptitle(title,weight='bold',fontsize=14)
        for ax,keys,unit in zip(axes,pairs,['Temperature (°C)','Soil moisture index']):
            for key in keys:
                ax.plot(part.timestamp,part[key],label=key,linewidth=1.55)
            if len(part)>96:
                for n in (A,B):
                    ax.axvline(df.timestamp[n],color='#c45429',ls='--',lw=1)
            ax.set_ylabel(unit if len(keys)>1 else keys[0])
            ax.legend(loc='upper right',ncol=2)
            ax.xaxis.set_major_formatter(dates.DateFormatter('%d %b' if len(part)>96 else '%d %b %H:%M'))
        axes[-1].set_xlabel('Simulation time' if len(part)==96 else 'Simulation time  /  dashed lines mark validation and test starts')
        save(fig,name)
