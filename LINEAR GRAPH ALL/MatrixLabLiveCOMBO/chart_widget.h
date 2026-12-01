#pragma once
#include <QtWidgets>
#include <array>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

struct SamplePoint {
    QVector<double> trials;
    QString hash;
    bool consistent=true;
    int p=0,n=0;
    int target=3;
    double median() const {
        auto a=trials; std::sort(a.begin(),a.end());
        int s=int(a.size());
        if(!s) return 0;
        return s%2?a[s/2]:(a[s/2-1]+a[s/2])/2.;
    }
    double low() const {return trials.isEmpty()?0:*std::min_element(trials.begin(),trials.end());}
    double high() const {return trials.isEmpty()?0:*std::max_element(trials.begin(),trials.end());}
};
struct DashboardData {
    std::array<QMap<int,SamplePoint>,8> series;
    std::array<int,8> latest{};
    int xmin=64,xmax=448,dp=1,dn=2,active=-1,activeM=0;
    int target=3;
    bool hasData() const {for(const auto& s:series) if(!s.isEmpty()) return true;return false;}
    void clear(){for(auto& s:series)s.clear();latest.fill(0);active=-1;activeM=0;}
};
inline const std::array<QColor,8> chartColors={QColor("#1765b0"),QColor("#008675"),QColor("#a6630b"),QColor("#7046ab"),QColor("#be4945"),QColor("#356b91"),QColor("#278344"),QColor("#7655b9")};
// Preserve the eight original colors. Distinct line patterns disambiguate
// similar-colored series in the combined view; every series keeps its own ID.
inline Qt::PenStyle combinedLineStyle(int id) {
    return id==5?Qt::DashLine:id==7?Qt::DashDotLine:Qt::SolidLine;
}
inline const std::array<QString,8> chartNames={"#1 Brute Force Original","#2 Brute Force Switched","#3 Brute Force Threaded","#4 Naive Recursive MPN","#5 Strassen Padded / 128","#6 Strassen Sequential / 256","#7 Strassen Threaded / 256","#8 Strassen Padded / 64"};
inline QString formatMs(double v) { if(v<.01)return QString::number(v,'f',5);if(v<1)return QString::number(v,'f',3);if(v<100)return QString::number(v,'f',2);return QString::number(v,'f',1); }

class ChartWidget final:public QWidget {
public:
    ChartWidget(DashboardData* data,int id,QWidget* parent=nullptr):QWidget(parent),data_(data),id_(id) {
        setMinimumSize(170,124);setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
        setMouseTracking(true);setToolTip("Measured median runtime; shaded band = observed minimum–maximum. Hollow points = incomplete trial set.");
    }
    void setLog(bool x){log_=x;update();}
    std::function<void()> onDoubleClick;
protected:
    void mouseDoubleClickEvent(QMouseEvent*) override {if(onDoubleClick)onDoubleClick();}
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);painter.setRenderHint(QPainter::Antialiasing);
        painter.fillRect(rect(),QColor("#ffffff"));
        const QColor text("#334155"),grid("#dce5ed"),axis("#64748b");
        const bool combined=id_<0;
        int xlo=data_->xmin,xhi=data_->xmax;
        if(xhi<=xlo) {xlo=std::max(0,xlo-1);xhi+=1;}
        double ymax=0,ymin=std::numeric_limits<double>::max();
        for(int i=0;i<8;++i) if(combined||i==id_) {
            for(auto it=data_->series[i].cbegin();it!=data_->series[i].cend();++it) {
                if(it->trials.isEmpty())continue;
                xlo=std::min(xlo,it.key());xhi=std::max(xhi,it.key());
                ymax=std::max(ymax,it->high());ymin=std::min(ymin,it->low());
            }
        }
        bool hasPoints=ymax>0;
        bool log=combined&&log_&&hasPoints;
        double lo=0,hi=1,step=.25;
        if(log) {lo=std::floor(std::log10(std::max(ymin,1e-8)));hi=std::ceil(std::log10(std::max(ymax,1e-8)));if(hi<=lo)hi=lo+1;step=std::max(1.,std::ceil((hi-lo)/6.));}
        else if(hasPoints) {
            double raw=ymax*1.08/4.; double power=std::pow(10.,std::floor(std::log10(raw)));
            double norm=raw/power;step=(norm<=1?1:norm<=2?2:norm<=2.5?2.5:norm<=5?5:10)*power;
            hi=std::ceil(ymax*1.08/step)*step;
        }
        QFont f=font();f.setPixelSize(combined?12:10);painter.setFont(f);
        QFontMetrics fm(f);
        int left=std::max(46,fm.horizontalAdvance(formatMs(log?std::pow(10.,hi):hi))+18);
        const qreal bottomMargin=combined?38:32;
        QRectF area(left,12,std::max(20,width()-left-14),std::max(20.,height()-12-bottomMargin));
        auto px=[&](double x){return area.left()+area.width()*(x-xlo)/std::max(1,xhi-xlo);};
        auto py=[&](double y){double v=log?std::log10(std::max(y,1e-8)):y;return area.bottom()-area.height()*(v-lo)/(hi-lo);};
        painter.setPen(QPen(grid,1,Qt::DashLine));
        for(double val=lo;val<=hi+step*.01;val+=step) {
            double y=py(log?std::pow(10.,val):val);
            painter.setPen(QPen(grid,1,Qt::DashLine));painter.drawLine(QPointF(area.left(),y),QPointF(area.right(),y));
            painter.setPen(text);
            QString label=log?QString("10^%1").arg(int(val)):(val==0?"0":QString::number(val,'g',3));
            painter.drawText(QRectF(2,y-8,left-7,16),Qt::AlignRight|Qt::AlignVCenter,label);
        }
        int ticks=combined?7:(area.width()>270?7:5);
        for(int i=0;i<ticks;++i) {
            int val=int(std::lround(xlo+(xhi-xlo)*i/double(ticks-1)));
            double x=px(val);painter.setPen(QPen(grid,1,Qt::DashLine));painter.drawLine(QPointF(x,area.top()),QPointF(x,area.bottom()));
            painter.setPen(text);painter.drawText(QRectF(x-24,area.bottom()+4,48,14),Qt::AlignCenter,QString::number(val));
        }
        painter.setPen(QPen(axis,1));painter.drawLine(area.bottomLeft(),area.bottomRight());painter.drawLine(area.bottomLeft(),area.topLeft());
        painter.setPen(text);painter.drawText(QRectF(area.left(),height()-14,area.width(),12),Qt::AlignCenter,"Input size m");
        painter.save();painter.translate(10,area.center().y());painter.rotate(-90);painter.drawText(QRectF(-area.height()/2,-7,area.height(),12),Qt::AlignCenter,log?"Runtime (ms, log)":"Runtime (ms)");painter.restore();
        // Exact dimension at which the next padded size is required, or the square core first exceeds 256.
        if(!combined&&id_>=4) {
            int maxOff=std::max({0,data_->dp,data_->dn});int minOff=std::min({0,data_->dp,data_->dn});
            int threshold=(id_==4||id_==7)?257-maxOff:257-minOff;
            if(threshold>=xlo&&threshold<=xhi) {
                double x=px(threshold);painter.setPen(QPen(QColor("#6488b4"),1,Qt::DashDotLine));painter.drawLine(QPointF(x,area.top()),QPointF(x,area.bottom()));
                painter.setPen(QColor("#315b87"));QString tag=(id_==4||id_==7)?"pad → 512":"core > 256";
                painter.drawText(QRectF(std::min(x+3,area.right()-74),area.top()+1,74,13),Qt::AlignLeft,tag);
            }
        }
        if(data_->active>=0 && (combined || data_->active==id_)) {
            double x=px(data_->activeM);
            QColor activeColor=chartColors[data_->active];QColor activeFill=activeColor;activeFill.setAlpha(25);
            painter.fillRect(QRectF(x-3,area.top(),6,area.height()),activeFill);
            painter.setPen(QPen(activeColor,1,Qt::DotLine));
            painter.drawLine(QPointF(x,area.top()),QPointF(x,area.bottom()));
        }
        if(!hasPoints) {
            painter.setPen(QColor("#64748b"));painter.drawText(area,Qt::AlignCenter,(data_->active>=0&&(combined||data_->active==id_))?"Measuring first point…":"Awaiting measured runs");return;
        }
        painter.save();painter.setClipRect(area.adjusted(-4,-4,4,4));
        for(int i=0;i<8;++i) if(combined||i==id_) {
            const auto& s=data_->series[i];QVector<QPointF> med,low,high;
            QVector<bool> full;
            for(auto it=s.cbegin();it!=s.cend();++it) {
                if(it->trials.isEmpty())continue;
                med.append({px(it.key()),py(it->median())});low.append({px(it.key()),py(it->low())});high.append({px(it.key()),py(it->high())});full.append(it->trials.size()>=it->target);
            }
            if(med.isEmpty())continue;
            QColor c=chartColors[i];
            if(!combined&&med.size()>1) {
                QPolygonF band;for(auto v:high)band<<v;for(int j=int(low.size())-1;j>=0;--j)band<<low[j];
                QColor fill=c;fill.setAlpha(43);painter.setPen(Qt::NoPen);painter.setBrush(fill);painter.drawPolygon(band);
            }
            painter.setBrush(Qt::NoBrush);painter.setPen(QPen(c,combined?2.2:2.0,combined?combinedLineStyle(i):Qt::SolidLine));
            if(med.size()>1)painter.drawPolyline(QPolygonF(med));
            for(int j=0;j<med.size();++j) {
                if(!combined) {QColor whisker=c;whisker.setAlpha(100);painter.setPen(QPen(whisker,1));painter.drawLine(low[j],high[j]);}
                painter.setPen(QPen(c,1.5));painter.setBrush(full[j]?c:QColor("#ffffff"));painter.drawEllipse(med[j],3.1,3.1);
            }
        }
        painter.restore();
    }
private:
    DashboardData* data_;int id_;bool log_=false;
};
