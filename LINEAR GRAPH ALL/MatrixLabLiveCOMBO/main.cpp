#include <QtWidgets>
#include <QProcess>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QElapsedTimer>
#include <QSaveFile>
#include <QPointer>
#include <QSignalBlocker>
#include "chart_widget.h"
#include "matrix_algorithms.h"

class MainWindow final : public QMainWindow {
    struct Job {int id,m,trial;};
    DashboardData data;
    QComboBox *algorithm=nullptr,*timing=nullptr;
    QSpinBox *first=nullptr,*last=nullptr,*step=nullptr,*shared=nullptr,*cols=nullptr,*trials=nullptr,*seed=nullptr,*maxValue=nullptr;
    QPushButton *run=nullptr,*all=nullptr,*stop=nullptr,*clear=nullptr,*exportCsv=nullptr,*generate=nullptr,*compare=nullptr;
    QPlainTextEdit* code=nullptr;
    QTableWidget *a=nullptr,*b=nullptr,*c=nullptr,*summary=nullptr;
    QLabel *dimensions=nullptr,*elapsed=nullptr,*status=nullptr,*note=nullptr,*completed=nullptr;
    QProgressBar *progress=nullptr;
    QVector<QPointer<ChartWidget>> charts;
    ChartWidget* combinedPreview=nullptr;
    QCheckBox* previewLog=nullptr;
    QPointer<QDialog> combinedDialog;
    QPointer<ChartWidget> combinedExpanded;
    QPointer<QCheckBox> expandedLog;
    QProcess process;
    QElapsedTimer clock;
    QTimer ticker;
    QVector<Job> jobs;
    int next=0,done=0,failed=0;
    bool running=false,stopping=false;
    QString settingsKey;
    QStringList errors;
    QMap<int,QString> referenceHashes;
    static QSpinBox* spin(int value,int minimum,int maximum) {
        auto* s=new QSpinBox;s->setRange(minimum,maximum);s->setValue(value);s->setMinimumWidth(66);return s;
    }
    static QTableWidget* preview() {
        auto* t=new QTableWidget(8,8);t->setEditTriggers(QAbstractItemView::NoEditTriggers);
        t->setSelectionMode(QAbstractItemView::NoSelection);t->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
        t->verticalHeader()->setDefaultSectionSize(21);t->horizontalHeader()->setMinimumSectionSize(22);
        t->setAlternatingRowColors(true);t->setMinimumHeight(78);return t;
    }
    static QGroupBox* panel(const QString& name,QWidget* contents) {
        auto* box=new QGroupBox(name);auto* l=new QVBoxLayout(box);l->setContentsMargins(8,10,8,7);l->setSpacing(3);l->addWidget(contents);return box;
    }
    static void put(QTableWidget* t,int i,int j,const QString& value) {
        auto* item=t->item(i,j);if(!item){item=new QTableWidgetItem;t->setItem(i,j,item);}item->setText(value);item->setTextAlignment(Qt::AlignCenter);
    }
    static void setMatrix(QTableWidget* t,const ml::Matrix& v) {
        t->clearContents();for(int i=0;i<std::min(8,int(v.size()));++i)for(int j=0;j<std::min(8,int(v[i].size()));++j)put(t,i,j,QString::number(v[i][j]));
    }
    QString key() const {return QString("%1/%2/%3/%4/%5/%6/%7/%8/%9").arg(first->value()).arg(last->value()).arg(step->value()).arg(shared->value()).arg(cols->value()).arg(trials->value()).arg(seed->value()).arg(maxValue->value()).arg(timing->currentIndex());}
    void updateDimensions(int m) {dimensions->setText(QString("A: %1 × %2     B: %2 × %3     C: %1 × %3").arg(m).arg(m+shared->value()).arg(m+cols->value()));}
    void showInputs(int m) {
        updateDimensions(m);int p=m+shared->value(),n=m+cols->value();
        if(m<1||p<1||n<1||p>5000||n>5000)return;
        setMatrix(a,ml::randomMatrix(std::min(m,8),p,ml::seedA(seed->value()),maxValue->value()));
        setMatrix(b,ml::randomMatrix(std::min(p,8),n,ml::seedB(seed->value()),maxValue->value()));
    }
    void showCode(int id) {
        QString file=id<=3?"brute_force.h":id==4?"naive_recursive.h":(id==5||id==8)?"strassen_padded.h":"strassen_no_padding.h";
        QFile f(":/source/algorithms/"+file);QString s;if(f.open(QIODevice::ReadOnly))s=QString::fromUtf8(f.readAll());
        code->setPlainText(QString("// %1\n// Integrated algorithm source; see matrix_algorithms.h for timing and dispatch.\n\n").arg(QString::fromUtf8(ml::names[id-1]))+s);
        if(id==2||id==3){auto cursor=code->document()->find(id==2?"inline Matrix bruteSwitched":"inline Matrix bruteThreaded");if(!cursor.isNull()){code->setTextCursor(cursor);code->ensureCursorVisible();}}
    }
    void redraw() {
        for(int i=int(charts.size())-1;i>=0;--i) {
            if(charts[i]) charts[i]->update();
            else charts.removeAt(i);
        }
    }
    void setCombinedLog(bool enabled) {
        if(combinedPreview) combinedPreview->setLog(enabled);
        if(combinedExpanded) combinedExpanded->setLog(enabled);
        if(previewLog && previewLog->isChecked()!=enabled) {
            QSignalBlocker blocker(previewLog); previewLog->setChecked(enabled);
        }
        if(expandedLog && expandedLog->isChecked()!=enabled) {
            QSignalBlocker blocker(expandedLog.data()); expandedLog->setChecked(enabled);
        }
    }
    static QGridLayout* combinedLegend(bool compact) {
        static const std::array<QString,8> shortNames={"#1 Original","#2 Switched","#3 BF Threaded","#4 Recursive MPN","#5 Padded / 128","#6 Seq. / 256","#7 Threaded / 256","#8 Padded / 64"};
        auto* grid=new QGridLayout;grid->setContentsMargins(0,0,0,0);grid->setHorizontalSpacing(8);grid->setVerticalSpacing(2);
        for(int i=0;i<8;++i) {
            auto* item=new QWidget; auto* row=new QHBoxLayout(item);row->setContentsMargins(0,0,0,0);row->setSpacing(4);
            QPixmap swatch(36,14);swatch.fill(Qt::transparent);
            QPainter paint(&swatch);paint.setRenderHint(QPainter::Antialiasing);
            paint.setPen(QPen(chartColors[i],2,combinedLineStyle(i)));paint.drawLine(1,7,35,7);
            paint.setPen(QPen(chartColors[i],1.4));paint.setBrush(chartColors[i]);paint.drawEllipse(QPointF(18,7),3,3);paint.end();
            auto* sample=new QLabel;sample->setPixmap(swatch);row->addWidget(sample);
            auto* label=new QLabel(compact?shortNames[i]:chartNames[i]);label->setToolTip(chartNames[i]);label->setStyleSheet(compact?"font-size:10px;font-weight:600;":"font-size:13px;font-weight:600;");row->addWidget(label,1);
            grid->addWidget(item,i/2,i%2);
        }
        return grid;
    }
    void setBusy(bool busy) {
        for(QWidget* w:QList<QWidget*>{algorithm,timing,first,last,step,shared,cols,trials,seed,maxValue,run,all,clear,generate})w->setEnabled(!busy);
        stop->setEnabled(busy);exportCsv->setEnabled(!busy&&data.hasData());
    }
    void resetData() {data.clear();referenceHashes.clear();settingsKey.clear();c->clearContents();refreshSummary();redraw();progress->setValue(0);elapsed->setText("0 ms");status->setText("Ready to benchmark");completed->setText("No completed trials");exportCsv->setEnabled(false);}
    void refreshSummary() {
        for(int i=0;i<8;++i) {
            int m=data.latest[i];const auto& series=data.series[i];
            if(!m||!series.contains(m)) {for(int j=1;j<6;++j)put(summary,i,j,"—");continue;}
            const auto& s=series[m];put(summary,i,1,QString::number(m));put(summary,i,2,formatMs(s.median()));put(summary,i,3,formatMs(s.low())+" – "+formatMs(s.high()));put(summary,i,4,QString("%1/%2").arg(s.trials.size()).arg(s.target));
            QString speed="—";if(data.series[0].contains(m)&&data.series[0][m].median()>0&&s.median()>0)speed=QString::number(data.series[0][m].median()/s.median(),'f',2)+"×";
            put(summary,i,5,speed);
            summary->item(i,0)->setToolTip(s.consistent?"Trial checksums agree with available matching results.":"Warning: result checksum mismatch.");
            summary->item(i,0)->setForeground(s.consistent?QBrush(QColor("#243b53")):QBrush(QColor("#bd2e35")));
        }
    }
    QString workerPath() const {
#ifdef Q_OS_WIN
        return QCoreApplication::applicationDirPath()+"/MatrixLabWorker.exe";
#else
        return QCoreApplication::applicationDirPath()+"/MatrixLabWorker";
#endif
    }
    void start(bool every) {
        if(running)return;
        QVector<int> sizes;int lo=first->value(),hi=last->value();
        if(lo>hi){QMessageBox::warning(this,"Invalid sweep","Start size must not exceed end size.");return;}
        for(int m=lo;m<=hi;m+=step->value())sizes<<m;
        if(sizes.isEmpty())return;
        if(sizes.size()>500){QMessageBox::warning(this,"Sweep too large","Use at most 500 distinct input sizes.");return;}
        QVector<int> ids;if(every)for(int i=1;i<=8;++i)ids<<i;else ids<<algorithm->currentIndex()+1;
        try {for(int m:sizes)for(int id:ids)ml::validate(id,m,m+shared->value(),m+cols->value(),maxValue->value());}
        catch(const std::exception& e){QMessageBox::warning(this,"Input safety check",QString::fromUtf8(e.what()));return;}
        if(!QFileInfo::exists(workerPath())){QMessageBox::critical(this,"Worker missing","Build both CMake targets. MatrixLabWorker must be next to MatrixLabLive.");return;}
        if(data.hasData()&&settingsKey!=key()) {
            if(QMessageBox::question(this,"New benchmark settings","The input or timing settings changed. Clear previous samples to keep comparisons consistent?")!=QMessageBox::Yes)return;
            resetData();
        }
        settingsKey=key();data.xmin=lo;data.xmax=hi;data.dp=shared->value();data.dn=cols->value();data.target=trials->value();
        // A repeated run replaces that algorithm's previous trial series; others stay on screen.
        for(int id:ids){data.series[id-1].clear();data.latest[id-1]=0;}
        referenceHashes.clear();for(int i=0;i<8;++i)for(auto it=data.series[i].cbegin();it!=data.series[i].cend();++it)if(!referenceHashes.contains(it.key()))referenceHashes[it.key()]=it->hash;
        jobs.clear();for(int m:sizes)for(int id:ids)for(int t=0;t<trials->value();++t)jobs.append({id,m,t+1});
        next=done=failed=0;errors.clear();running=true;stopping=false;progress->setRange(0,jobs.size());progress->setValue(0);setBusy(true);refreshSummary();redraw();nextJob();
    }
    void nextJob() {
        if(stopping||next>=jobs.size()){finishSweep();return;}
        const Job j=jobs[next];data.active=j.id-1;data.activeM=j.m;
        showInputs(j.m);showCode(j.id);c->clearContents();
        status->setText(QString("Running #%1 · size %2 · trial %3/%4").arg(j.id).arg(j.m).arg(j.trial).arg(trials->value()));
        completed->setText(QString("%1 / %2 completed · %3 failed").arg(done).arg(jobs.size()).arg(failed));
        process.setProgram(workerPath());process.setArguments({QString::number(j.id),QString::number(j.m),QString::number(j.m+shared->value()),QString::number(j.m+cols->value()),QString::number(seed->value()),QString::number(maxValue->value()),QString::number(timing->currentIndex())});
        clock.restart();elapsed->setText("0 ms");ticker.start(50);process.start();redraw();
    }
    void finishSweep() {
        ticker.stop();running=false;data.active=-1;data.activeM=0;setBusy(false);refreshSummary();redraw();
        status->setText(stopping?"Stopped · completed samples retained":failed?"Sweep finished with errors":"Sweep completed");
        completed->setText(QString("%1 successful / %2 planned · %3 failed").arg(done).arg(jobs.size()).arg(failed));
        if(!errors.isEmpty())status->setToolTip(errors.join('\n'));else status->setToolTip(QString());
    }
    void recordFailure(const QString& error) {++failed;errors<<QString("#%1, m=%2: %3").arg(jobs[next].id).arg(jobs[next].m).arg(error);}
    void processFinished(int exitCode,QProcess::ExitStatus exitStatus) {
        if(!running)return;ticker.stop();
        QByteArray out=process.readAllStandardOutput();QString err=QString::fromUtf8(process.readAllStandardError()).trimmed();
        if(stopping){finishSweep();return;}
        const Job j=jobs[next];QJsonParseError pe;auto doc=QJsonDocument::fromJson(out,&pe);auto obj=doc.object();
        double ms=obj.value("ms").toDouble(-1);QString hash=obj.value("hash").toString();
        if(exitStatus!=QProcess::NormalExit||exitCode||pe.error!=QJsonParseError::NoError||ms<=0||hash.isEmpty()) {
            recordFailure(err.isEmpty()?"Worker failed or returned invalid data":err);
        } else {
            auto& s=data.series[j.id-1][j.m];s.p=j.m+shared->value();s.n=j.m+cols->value();s.target=trials->value();
            if(!s.hash.isEmpty()&&s.hash!=hash)s.consistent=false;
            if(referenceHashes.contains(j.m)&&referenceHashes[j.m]!=hash)s.consistent=false;else referenceHashes[j.m]=hash;
            if(s.hash.isEmpty())s.hash=hash;s.trials.append(ms);data.latest[j.id-1]=j.m;++done;
            auto rows=obj.value("preview").toArray();c->clearContents();for(int i=0;i<std::min(8,int(rows.size()));++i){auto row=rows[i].toArray();for(int k=0;k<std::min(8,int(row.size()));++k)put(c,i,k,QString::number(row[k].toInt()));}
            elapsed->setText(formatMs(ms)+" ms");
        }
        ++next;progress->setValue(next);refreshSummary();redraw();QTimer::singleShot(50,this,[this]{if(running)nextJob();});
    }
    void stopSweep(){if(!running)return;stopping=true;status->setText("Stopping current trial…");if(process.state()!=QProcess::NotRunning)process.kill();else finishSweep();}
    void exportData(){QString path=QFileDialog::getSaveFileName(this,"Export benchmark trials","MatrixLab_runtime.csv","CSV (*.csv)");if(path.isEmpty())return;QSaveFile file(path);if(!file.open(QIODevice::WriteOnly|QIODevice::Text)){QMessageBox::warning(this,"Export",file.errorString());return;}QTextStream out(&file);out<<"algorithm_id,algorithm,m,p,n,trial,runtime_ms,median_ms,min_ms,max_ms,seed,max_value,timing_mode,checksum,checksum_consistent\n";
        for(int i=0;i<8;++i)for(auto it=data.series[i].cbegin();it!=data.series[i].cend();++it)for(int t=0;t<it->trials.size();++t)out<<i+1<<",\""<<QString::fromUtf8(ml::names[i])<<"\","<<it.key()<<','<<it->p<<','<<it->n<<','<<t+1<<','<<QString::number(it->trials[t],'g',15)<<','<<QString::number(it->median(),'g',15)<<','<<QString::number(it->low(),'g',15)<<','<<QString::number(it->high(),'g',15)<<','<<settingsKey.split('/').value(6)<<','<<settingsKey.split('/').value(7)<<','<<settingsKey.split('/').value(8)<<','<<it->hash<<','<<(it->consistent?"yes":"no")<<'\n';out.flush();if(!file.commit())QMessageBox::warning(this,"Export",file.errorString());}
    void openChart(int id) {
        if(id<0 && combinedDialog) {
            combinedDialog->showMaximized();combinedDialog->raise();combinedDialog->activateWindow();return;
        }
        auto* dialog=new QDialog(this);dialog->setAttribute(Qt::WA_DeleteOnClose);
        dialog->setWindowFlags(Qt::Window|Qt::WindowTitleHint|Qt::WindowSystemMenuHint|Qt::WindowMinMaxButtonsHint|Qt::WindowCloseButtonHint);
        dialog->setWindowModality(Qt::NonModal);
        dialog->setWindowTitle(id<0?"MatrixLab — Combined Scalability Comparison":chartNames[id]);dialog->resize(1050,680);
        auto* l=new QVBoxLayout(dialog);auto* heading=new QLabel(id<0?"MatrixLab Scalability Comparison — Live":chartNames[id]);heading->setStyleSheet("font-size:22px;font-weight:700;color:#173b68;");l->addWidget(heading);
        auto* graph=new ChartWidget(&data,id);charts<<QPointer<ChartWidget>(graph);l->addWidget(graph,1);
        if(id<0) {
            combinedDialog=dialog;combinedExpanded=graph;
            auto* controls=new QHBoxLayout;
            auto* log=new QCheckBox("Logarithmic runtime scale");expandedLog=log;
            log->setChecked(previewLog?previewLog->isChecked():true);graph->setLog(log->isChecked());
            connect(log,&QCheckBox::toggled,this,[this](bool on){setCombinedLog(on);});controls->addWidget(log);controls->addStretch();
            auto* restore=new QPushButton("Restore / Maximize");connect(restore,&QPushButton::clicked,dialog,[dialog]{if(dialog->isMaximized())dialog->showNormal();else dialog->showMaximized();});controls->addWidget(restore);
            auto* close=new QPushButton("Close");connect(close,&QPushButton::clicked,dialog,&QDialog::close);controls->addWidget(close);l->addLayout(controls);
            l->addLayout(combinedLegend(false));
        }
        auto* hint=new QLabel("Measured medians from the same live trial data as the individual charts. Hollow points = incomplete trial set.");l->addWidget(hint);
        if(id<0)dialog->showMaximized();else dialog->show();
    }
public:
    MainWindow(){
        setWindowTitle("MatrixLab — Live Scalability Benchmark");resize(1500,950);setMinimumSize(1050,740);
        auto* root=new QWidget;root->setObjectName("root");setCentralWidget(root);auto* main=new QVBoxLayout(root);main->setContentsMargins(12,9,12,9);main->setSpacing(7);
        auto* top=new QHBoxLayout;auto* brand=new QLabel("MatrixLab");brand->setStyleSheet("font-size:25px;font-weight:800;color:#153b68;");top->addWidget(brand);auto* subtitle=new QLabel("LIVE SCALABILITY  /  CPU BENCHMARK");subtitle->setStyleSheet("font-size:12px;font-weight:700;color:#527397;");top->addWidget(subtitle);top->addStretch();auto* cores=new QLabel(QString("Hardware threads: %1").arg(std::thread::hardware_concurrency()));top->addWidget(cores);main->addLayout(top);
        auto* controls=new QGridLayout;controls->setHorizontalSpacing(6);controls->setVerticalSpacing(4);
        algorithm=new QComboBox;for(auto n:ml::names)algorithm->addItem(QString::fromUtf8(n));algorithm->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);algorithm->setMinimumContentsLength(22);
        timing=new QComboBox;timing->addItems({"End-to-end (fair)","Original code timing"});timing->setToolTip("End-to-end includes result allocation, padding and trimming; both modes exclude input generation.");
        first=spin(64,1,5000);last=spin(448,1,5000);step=spin(64,1,5000);shared=spin(1,-4999,4999);cols=spin(2,-4999,4999);trials=spin(3,1,20);seed=spin(42,0,2147483647);maxValue=spin(100,1,100);
        auto add=[&](int row,int col,const QString& label,QWidget* w){controls->addWidget(new QLabel(label),row,col);controls->addWidget(w,row,col+1);};
        add(0,0,"Algorithm",algorithm);add(0,2,"Start m",first);add(0,4,"End m",last);add(0,6,"Step",step);add(0,8,"Trials",trials);add(0,10,"Timing",timing);
        add(1,0,"Seed",seed);add(1,2,"p − m",shared);add(1,4,"n − m",cols);add(1,6,"Max value",maxValue);
        generate=new QPushButton("Preview inputs");controls->addWidget(generate,1,8,1,2);auto* dimsHint=new QLabel("A(m×p) · B(p×n)");controls->addWidget(dimsHint,1,10,1,2);controls->setColumnStretch(1,2);main->addLayout(controls);
        auto* buttons=new QHBoxLayout;run=new QPushButton("Run Selected");all=new QPushButton("Run All 8");stop=new QPushButton("Stop");clear=new QPushButton("Clear");exportCsv=new QPushButton("Export CSV");compare=new QPushButton("Combined Graph");run->setObjectName("primary");all->setObjectName("primary");stop->setObjectName("stop");for(auto* w:{run,all,stop,clear,exportCsv,compare})buttons->addWidget(w);buttons->addStretch();dimensions=new QLabel;dimensions->setStyleSheet("color:#245c94;font-weight:700;");buttons->addWidget(dimensions);main->addLayout(buttons);
        auto* upper=new QSplitter(Qt::Horizontal);auto* left=new QWidget;auto* ll=new QVBoxLayout(left);ll->setContentsMargins(0,0,0,0);auto* tabs=new QTabWidget;code=new QPlainTextEdit;code->setReadOnly(true);code->setFont(QFont("Consolas",9));code->setLineWrapMode(QPlainTextEdit::NoWrap);tabs->addTab(code,"Code");auto* overview=new QLabel("<b>Runtime versus input size</b><br><br>Each algorithm receives the same seeded matrices at each input dimension.<br><br>Run Selected updates one chart. Run All 8 measures all algorithms in size order. Each completed trial updates its median and observed min–max.<br><br>Double-click any graph to maximize it. The combined preview uses the same live trial data. Click Maximize on it (or Combined Graph) for a full-window comparison; the benchmark continues in real time. Export CSV preserves each measured trial.<br><br>Default dimensions: A = m × (m+1), B = (m+1) × (m+2).");overview->setWordWrap(true);overview->setAlignment(Qt::AlignTop);overview->setMargin(12);tabs->addTab(overview,"Overview");ll->addWidget(tabs);upper->addWidget(left);
        auto* right=new QWidget;auto* rg=new QGridLayout(right);rg->setContentsMargins(0,0,0,0);rg->setSpacing(5);a=preview();b=preview();c=preview();rg->addWidget(panel("Matrix A (preview)",a),0,0);rg->addWidget(panel("Matrix B (preview)",b),0,1);rg->addWidget(panel("Result C = A × B (preview)",c),1,0);
        auto* timerBox=new QWidget;auto* tl=new QVBoxLayout(timerBox);tl->setContentsMargins(3,0,3,0);elapsed=new QLabel("0 ms");elapsed->setStyleSheet("font-size:25px;font-weight:800;color:#15803d;");status=new QLabel("Ready to benchmark");status->setWordWrap(true);completed=new QLabel("No completed trials");progress=new QProgressBar;progress->setRange(0,1);progress->setValue(0);progress->setTextVisible(false);tl->addWidget(elapsed);tl->addWidget(status);tl->addWidget(progress);tl->addWidget(completed);tl->addStretch();rg->addWidget(panel("Execution Time",timerBox),1,1);upper->addWidget(right);upper->setStretchFactor(0,4);upper->setStretchFactor(1,6);upper->setMinimumHeight(215);
        auto* vertical=new QSplitter(Qt::Vertical);vertical->addWidget(upper);
        auto* graphArea=new QWidget;auto* gl=new QVBoxLayout(graphArea);gl->setContentsMargins(0,0,0,0);gl->setSpacing(4);auto* graphHead=new QHBoxLayout;auto* gt=new QLabel("Running Time vs. Input Size — Live");gt->setStyleSheet("font-size:17px;font-weight:700;color:#173b68;");graphHead->addWidget(gt);graphHead->addStretch();note=new QLabel("Median · min–max · hollow = partial trial set · double-click to maximize");graphHead->addWidget(note);gl->addLayout(graphHead);auto* grid=new QGridLayout;grid->setSpacing(6);
        for(int i=0;i<8;++i){auto* cell=new QGroupBox(chartNames[i]);cell->setStyleSheet("QGroupBox { color:"+chartColors[i].name()+"; }");auto* cl=new QVBoxLayout(cell);cl->setContentsMargins(4,8,4,3);auto* graph=new ChartWidget(&data,i);graph->onDoubleClick=[this,i]{openChart(i);};charts<<QPointer<ChartWidget>(graph);cl->addWidget(graph);grid->addWidget(cell,i/4,i%4);grid->setColumnStretch(i%4,1);grid->setRowStretch(i/4,1);}auto* chartSplit=new QSplitter(Qt::Horizontal);
        auto* individual=new QWidget;auto* individualLayout=new QVBoxLayout(individual);individualLayout->setContentsMargins(0,0,0,0);individualLayout->addLayout(grid);chartSplit->addWidget(individual);
        auto* comboPanel=new QGroupBox("Combined Scalability — Live");auto* comboLayout=new QVBoxLayout(comboPanel);comboLayout->setContentsMargins(6,9,6,5);comboLayout->setSpacing(4);
        auto* comboControls=new QHBoxLayout;previewLog=new QCheckBox("Log scale");previewLog->setChecked(true);comboControls->addWidget(previewLog);comboControls->addStretch();
        auto* maximizeCombo=new QPushButton("Maximize");maximizeCombo->setToolTip("Open the live combined graph in a maximized window");comboControls->addWidget(maximizeCombo);comboLayout->addLayout(comboControls);
        combinedPreview=new ChartWidget(&data,-1);combinedPreview->setLog(true);combinedPreview->onDoubleClick=[this]{openChart(-1);};charts<<QPointer<ChartWidget>(combinedPreview);comboLayout->addWidget(combinedPreview,1);
        comboLayout->addLayout(combinedLegend(true));comboPanel->setMinimumWidth(280);chartSplit->addWidget(comboPanel);
        chartSplit->setChildrenCollapsible(false);chartSplit->setStretchFactor(0,3);chartSplit->setStretchFactor(1,1);chartSplit->setSizes({1100,380});gl->addWidget(chartSplit,1);vertical->addWidget(graphArea);
        connect(maximizeCombo,&QPushButton::clicked,this,[this]{openChart(-1);});connect(previewLog,&QCheckBox::toggled,this,[this](bool on){setCombinedLog(on);});
        summary=new QTableWidget(8,6);summary->setHorizontalHeaderLabels({"Algorithm","Latest m","Median (ms)","Min – Max (ms)","Trials","Speedup vs #1"});summary->verticalHeader()->hide();summary->verticalHeader()->setDefaultSectionSize(19);summary->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Stretch);for(int j=1;j<6;++j)summary->horizontalHeader()->setSectionResizeMode(j,QHeaderView::ResizeToContents);summary->setEditTriggers(QAbstractItemView::NoEditTriggers);summary->setAlternatingRowColors(true);for(int i=0;i<8;++i){put(summary,i,0,QString::fromUtf8(ml::names[i]));summary->item(i,0)->setTextAlignment(Qt::AlignLeft|Qt::AlignVCenter);}vertical->addWidget(panel("Results Summary — latest measured input per algorithm",summary));vertical->setStretchFactor(0,3);vertical->setStretchFactor(1,5);vertical->setStretchFactor(2,1);vertical->setSizes({260,440,180});main->addWidget(vertical,1);
        setBusy(false);refreshSummary();showInputs(first->value());showCode(1);
        connect(algorithm,qOverload<int>(&QComboBox::currentIndexChanged),this,[this](int i){showCode(i+1);});connect(generate,&QPushButton::clicked,this,[this]{showInputs(first->value());c->clearContents();});connect(run,&QPushButton::clicked,this,[this]{start(false);});connect(all,&QPushButton::clicked,this,[this]{start(true);});connect(stop,&QPushButton::clicked,this,[this]{stopSweep();});connect(clear,&QPushButton::clicked,this,[this]{resetData();});connect(exportCsv,&QPushButton::clicked,this,[this]{exportData();});connect(compare,&QPushButton::clicked,this,[this]{openChart(-1);});
        connect(&ticker,&QTimer::timeout,this,[this]{if(running)elapsed->setText(QString::number(clock.elapsed()/1000.0,'f',2)+" s elapsed");});connect(&process,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),this,[this](int code,QProcess::ExitStatus state){processFinished(code,state);});connect(&process,&QProcess::errorOccurred,this,[this](QProcess::ProcessError e){if(e==QProcess::FailedToStart&&running){ticker.stop();recordFailure(process.errorString());++next;progress->setValue(next);finishSweep();}});
    }
    ~MainWindow() override {if(process.state()!=QProcess::NotRunning){process.disconnect(this);process.kill();process.waitForFinished(1000);}}
};
int main(int argc,char** argv) {
    QApplication app(argc,argv);app.setStyle("Fusion");app.setFont(QFont("Segoe UI",9));
    app.setStyleSheet(R"(
    QWidget {background:#ffffff;color:#243b53;} QMainWindow,#root {background:#ffffff;}
    QGroupBox {background:#ffffff;border:1px solid #c6d5e6;border-radius:7px;margin-top:9px;padding-top:3px;font-weight:650;}
    QGroupBox::title {subcontrol-origin:margin;left:9px;padding:0 4px;background:#ffffff;color:#173b68;}
    QLineEdit,QSpinBox,QComboBox {background:white;border:1px solid #b9cce0;border-radius:4px;padding:4px;min-height:19px;}
    QPushButton {background:#eaf1fa;border:1px solid #b8cce4;border-radius:5px;padding:6px 12px;font-weight:600;color:#173b68;}
    QPushButton:hover {background:#dceafb;} QPushButton#primary {background:#1765b0;color:white;border-color:#1765b0;}
    QPushButton#primary:hover {background:#104d8a;} QPushButton#stop {background:#fff1f1;color:#ad3038;border-color:#e0a2a7;}
    QPushButton:disabled {color:#97a6b7;background:#edf1f5;border-color:#e0e7ef;}
    QPlainTextEdit {background:#f8fafc;border:1px solid #cbd8e6;color:#20334d;selection-background-color:#b8d7fa;}
    QTableWidget {background:white;alternate-background-color:#f2f6fb;gridline-color:#e1e8f0;border:1px solid #cbd8e6;font-size:11px;}
    QHeaderView::section {background:#eaf1fa;color:#244970;border:0;border-right:1px solid #d5e1ef;padding:3px;font-weight:600;}
    QTabWidget::pane {border:1px solid #c6d5e6;border-radius:4px;background:white;} QTabBar::tab {background:#eaf1fa;padding:6px 14px;border:1px solid #c6d5e6;} QTabBar::tab:selected {background:white;color:#1765b0;font-weight:700;}
    QProgressBar {border:1px solid #c6d5e6;border-radius:4px;background:#edf3f9;height:9px;} QProgressBar::chunk {background:#2381cb;border-radius:3px;}
    QSplitter::handle {background:#e4ecf6;} QToolTip {background:#fff;color:#243b53;border:1px solid #b9cce0;}
    )");MainWindow window;window.showMaximized();return app.exec();
}
