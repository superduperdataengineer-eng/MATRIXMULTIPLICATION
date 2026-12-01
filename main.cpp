// MatrixLab - Qt 6 Widgets benchmark dashboard
// 7 CPU algorithms + 7 matching CUDA GPU implementations.
// Worker process isolates long-running algorithms and supports Stop.
#include <QApplication>
#include <QMainWindow>
#include <QDialog>
#include <QVariant>
#include <QDockWidget>
#include <QMenuBar>
#include <QAction>
#include <QWidget>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QSplitter>
#include <QComboBox>
#include <QSpinBox>
#include <QCheckBox>
#include <QPushButton>
#include <QLabel>
#include <QPlainTextEdit>
#include <QTableWidget>
#include <QHeaderView>
#include <QMessageBox>
#include <QRandomGenerator>
#include <QElapsedTimer>
#include <QPainter>
#include <QPaintEvent>
#include <QFont>
#include <QTabWidget>
#include <QTextOption>
#include <QScrollBar>
#include <QScrollArea>
#include <QLibrary>
#include <QCoreApplication>
#include <QStringList>
#include <QTimer>
#include <QProcess>
#include <QDataStream>
#include <QFile>
#include <QDir>
#include <QTemporaryDir>
#include <QPixmap>
#include <QPalette>
#include <QFileInfo>
#include <QBrush>
#include <vector>
#include <thread>
#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <utility>
#include <stdexcept>
#include <memory>

#include "matrix_algorithms.h"
using Matrix = matrixlab::Matrix;
using std::vector;

inline constexpr int ALGORITHM_COUNT=14;
inline constexpr int CUDA_ALGORITHM_OFFSET=7;
inline QStringList algorithmNames() {
    return {
        "Brute Force (ORIGINAL)",
        "Brute Force (Threaded)",
        "Naive Recursive (Rectangular m x p x n, Threaded)",
        "Strassen (Padded, Threaded, Cutoff 64)",
        "Strassen (Padded, Threaded, Cutoff 128)",
        "Strassen (NO Padding, Sequential, Cutoff 256)",
        "Strassen (NO Padding, Threaded, Cutoff 256)",
        "CUDA: Brute Force",
        "CUDA: Brute Force (Parallel GPU)",
        "CUDA: Naive Recursive (Rectangular, 4 Streams)",
        "CUDA: Strassen (Padded, Cutoff 64)",
        "CUDA: Strassen (Padded, Cutoff 128)",
        "CUDA: Strassen (NO Padding, Sequential)",
        "CUDA: Strassen (NO Padding, Threaded)"
    };
}

inline QString algorithmSource(int index) {
    if(index<0||index>=ALGORITHM_COUNT) return {};
    const bool gpu=index>=CUDA_ALGORITHM_OFFSET;
    const int algo=gpu?index-CUDA_ALGORITHM_OFFSET+1:index+1;
    const QString filename=gpu?"matrix_cuda.cu":"matrix_algorithms.h";
    QFile file(QCoreApplication::applicationDirPath()+"/"+filename);
    if(!file.open(QIODevice::ReadOnly|QIODevice::Text))
        return "// Cannot read "+filename+" next to the executable.\n"
                                              "// Copy the source files via the provided CMakeLists.txt.\n";
    QString source=QString::fromUtf8(file.readAll());
    QString marker=gpu
                         ? ((algo==1||algo==2)?"// BEGIN CUDA ALGORITHMS 1 AND 2"
                            :algo==3?"// BEGIN CUDA ALGORITHM 3"
                            :algo==4||algo==5?"// BEGIN CUDA ALGORITHMS 4/5"
                                                     :"// BEGIN CUDA ALGORITHMS 6/7")
                         :QString("// BEGIN CPU ALGORITHM %1").arg(algo);
    int start=source.indexOf(marker);
    if(start>=0) {
        int end=source.indexOf(gpu?"// END CUDA":"// END CPU",start+marker.size());
        if(end>=0) {
            int endLine=source.indexOf('\n',end);
            QString chosen=source.mid(start,endLine<0?source.size()-start:endLine-start);
            return "// Selected: "+algorithmNames()[index]+"\n"
                                                               "// Full implementation and dependencies follow below.\n\n"
                   +chosen+"\n\n// ---- COMPLETE SOURCE FILE ----\n"+source;
        }
    }
    return source;
}

struct RunResult { Matrix C; double milliseconds=0; };

// CUDA DLL takes flat row-major arrays; conversion, device transfers and
// output conversion are included in the reported GPU time.
// Worker disk IO and DLL loading are excluded from all timings.
static RunResult executeCUDA(const Matrix& A,const Matrix& B,int mode) {
#ifdef _WIN32
    using Fn = int (__cdecl *)(const int*,const int*,int*,int,int,int,int);
#else
    using Fn = int (*)(const int*,const int*,int*,int,int,int,int);
#endif
    QLibrary library(QCoreApplication::applicationDirPath()+"/matrix_cuda.dll");
    if(!library.load()) throw std::runtime_error(library.errorString().toStdString());
    auto fn=reinterpret_cast<Fn>(library.resolve("multiplyCUDAAlgorithm"));
    if(!fn) throw std::runtime_error(library.errorString().toStdString());
    const int m=static_cast<int>(A.size()),p=static_cast<int>(B.size());
    const int n=static_cast<int>(B[0].size());
    QElapsedTimer timer;timer.start();
    std::vector<int> a(static_cast<std::size_t>(m)*p);
    std::vector<int> b(static_cast<std::size_t>(p)*n);
    std::vector<int> c(static_cast<std::size_t>(m)*n);
    for(int i=0;i<m;++i)
        std::copy(A[i].begin(),A[i].end(),a.begin()+static_cast<std::size_t>(i)*p);
    for(int i=0;i<p;++i)
        std::copy(B[i].begin(),B[i].end(),b.begin()+static_cast<std::size_t>(i)*n);
    const int err=fn(a.data(),b.data(),c.data(),m,p,n,mode);
    if(err) throw std::runtime_error("CUDA error code: "+std::to_string(err));
    RunResult result;
    result.C.assign(m,std::vector<int>(n));
    for(int i=0;i<m;++i)
        std::copy_n(c.begin()+static_cast<std::size_t>(i)*n,n,result.C[i].begin());
    result.milliseconds=timer.nsecsElapsed()/1e6;
    return result;
}

static RunResult executeAlgorithm(int index,const Matrix& A,const Matrix& B) {
    matrixlab::validate(A,B);
    if(index>=CUDA_ALGORITHM_OFFSET && index<ALGORITHM_COUNT)
        return executeCUDA(A,B,index-CUDA_ALGORITHM_OFFSET); // FIXED 7..13 -> 0..6
    QElapsedTimer timer;timer.start();
    RunResult result;
    result.C=matrixlab::runCpuAlgorithm(index,A,B);
    result.milliseconds=timer.nsecsElapsed()/1e6;
    return result;
}

static bool writeMatrix(QDataStream& stream,const Matrix& M) {
    for(const auto& row:M) for(int x:row) stream<<qint32(x);
    return stream.status()==QDataStream::Ok;
}
static bool readMatrix(QDataStream& stream,Matrix& M) {
    for(auto& row:M) for(int& x:row) { qint32 v;stream>>v;x=v; }
    return stream.status()==QDataStream::Ok;
}

static int matrixWorker(const QString& input,const QString& output) {
    QFile file(input);
    if(!file.open(QIODevice::ReadOnly)) return 10;
    QDataStream in(&file);in.setVersion(QDataStream::Qt_6_0);
    qint32 index,m,p,n;
    in>>index>>m>>p>>n;
    if(in.status()!=QDataStream::Ok || index<0||index>=ALGORITHM_COUNT ||
        m<1||p<1||n<1||m>10000||p>10000||n>10000) return 11;
    if(static_cast<qint64>(m)*p+static_cast<qint64>(p)*n+
            static_cast<qint64>(m)*n>250000000LL) return 12;
    try {
        Matrix A(m,std::vector<int>(p)),B(p,std::vector<int>(n));
        if(!readMatrix(in,A)||!readMatrix(in,B)) return 13;
        file.close();
        RunResult result=executeAlgorithm(index,A,B); // index is DIRECT, no legacy offset
        QFile outputFile(output);
        if(!outputFile.open(QIODevice::WriteOnly)) return 14;
        QDataStream out(&outputFile);out.setVersion(QDataStream::Qt_6_0);
        out<<result.milliseconds<<qint32(m)<<qint32(n);
        return writeMatrix(out,result.C)?0:15;
    } catch(const std::exception& e) {
        QFile errFile(output+".error");
        if(errFile.open(QIODevice::WriteOnly)) errFile.write(e.what());
        return 16;
    } catch(...) {
        QFile errFile(output+".error");
        if(errFile.open(QIODevice::WriteOnly)) errFile.write("Unexpected CPU/CUDA error");
        return 17;
    }
}

class PerformanceChart : public QWidget
{
    double times[ALGORITHM_COUNT] = {};

public:
    explicit PerformanceChart(QWidget *parent=nullptr)
        : QWidget(parent)
    {
        setMinimumHeight(660);
        setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
    }

    void setTimes(const double values[ALGORITHM_COUNT])
    {
        for (int i=0;i<ALGORITHM_COUNT;i++)
            times[i]=values[i];

        update();
    }

protected:
    void paintEvent(QPaintEvent *) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(rect(),QColor("#1d2430"));

        const QStringList names=algorithmNames();
        const QColor colors[]={
            QColor("#7455e8"),QColor("#8b5cf6"),QColor("#a78bfa"),QColor("#c4b5fd"),
            QColor("#2563eb"),QColor("#0891b2"),QColor("#059669"),QColor("#10b981"),
            QColor("#eab308"),QColor("#f97316"),QColor("#db2777"),QColor("#be185d"),
            QColor("#9333ea"),QColor("#f59e0b"),QColor("#f97316"),QColor("#ef4444"),
            QColor("#14b8a6"),QColor("#60a5fa"),QColor("#818cf8"),QColor("#c084fc"),
            QColor("#fb7185"),QColor("#fbbf24"),QColor("#34d399")
        };

        bool hasData=false;
        double maximum=0;

        for (double v:times) {
            if (v>=0) {
                hasData=true;
                maximum=std::max(maximum,v);
            }
        }

        if (!hasData) {
            p.setPen(QColor("#aab4c4"));
            p.drawText(rect(),Qt::AlignCenter,
                       "Run Compare All to display the graph");
            return;
        }

        const int left=65;
        const int right=20;
        const int top=105;
        const int bottom=245;

        QRect plot(left,top,
                   std::max(20,width()-left-right),
                   std::max(20,height()-top-bottom));

        // Logarithmic scale, with values below 1 ms
        // supported through a small positive floor.
        const double floorValue=0.001;
        const double maxValue=std::max(maximum*1.5,0.01);

        double logMin=std::log10(floorValue);
        double logMax=std::log10(maxValue);

        auto yFor=[&](double value) {
            double v=std::max(value,floorValue);
            double fraction=
                (std::log10(v)-logMin)/(logMax-logMin);

            return plot.bottom() -
                   fraction*plot.height();
        };

        p.setFont(QFont("Segoe UI",9));

        // Horizontal gridlines and log-axis labels.
        int minExponent=-3;
        int maxExponent=(int)std::ceil(logMax);

        for (int exponent=minExponent;
             exponent<=maxExponent;exponent++) {

            double value=std::pow(10.0,exponent);

            if (value>maxValue) continue;

            int y=(int)yFor(value);

            p.setPen(QColor("#394454"));
            p.drawLine(plot.left(),y,plot.right(),y);

            p.setPen(QColor("#b8c1cf"));

            QString tick=QString::number(value,'g',6);

            p.drawText(QRect(2,y-10,left-8,20),
                       Qt::AlignRight|Qt::AlignVCenter,
                       tick);
        }

        p.setPen(QColor("#d1d5db"));
        p.drawLine(plot.bottomLeft(),plot.bottomRight());

        int groupWidth=std::max(1,plot.width()/ALGORITHM_COUNT);
        int barWidth=std::max(2,std::min(85,groupWidth-3));

        for (int i=0;i<ALGORITHM_COUNT;i++) {

            int center=plot.left()+
                         groupWidth*i+groupWidth/2;

            if (times[i]>=0) {

                double y=yFor(times[i]);

                QRectF bar(
                    center-barWidth/2.0,
                    y,
                    barWidth,
                    plot.bottom()-y
                    );

                p.setPen(Qt::NoPen);
                p.setBrush(colors[i]);
                p.drawRoundedRect(bar,4,4);

                p.setPen(QColor("#f3f4f6"));
                p.setFont(QFont("Segoe UI",9,QFont::Bold));

                // Actual measured execution time above the bar, angled.
                // Keep it within the reserved top band even for tall bars.
                const double ms=times[i];
                QString elapsed;
                if (ms >= 60000.0)
                    elapsed=QString::number(ms/60000.0,'f',2)+" min";
                else if (ms >= 1000.0)
                    elapsed=QString::number(ms/1000.0,'f',2)+" s";
                else
                    elapsed=QString::number(ms,'f',ms < 1.0 ? 3 : 2)+" ms";
                p.save();
                p.translate(center-4, std::max(plot.top()+10,(int)y-10));
                p.rotate(-55);
                p.setPen(QColor("#f3f4f6"));
                p.setFont(QFont("Segoe UI",8,QFont::Bold));
                p.drawText(QPoint(0,0),elapsed);
                p.restore();
            }

            p.setPen(QColor("#d1d5db"));
            p.setFont(QFont("Segoe UI",9));

            p.drawText(
                QRect(center-groupWidth/2,
                      plot.bottom()+8,
                      groupWidth,38),
                Qt::AlignHCenter|Qt::AlignTop,
                QString::number(i+1)
                );

            // Steeply angled names fit within the chart width, even docked.
            p.save();
            p.translate(center-5,plot.bottom()+48);
            p.rotate(80);
            p.setPen(QColor("#e5e7eb"));
            p.setFont(QFont("Segoe UI",7));
            p.drawText(QPoint(0,0),names[i]);
            p.restore();
        }
    }
};

// ============================================================
// MAIN APPLICATION WINDOW
// ============================================================

class MatrixBackground : public QWidget {
public:
    using QWidget::QWidget;
protected:
    void paintEvent(QPaintEvent *) override {
        QPainter painter(this);
        painter.fillRect(rect(), QColor("#101722"));
        QPixmap bg(QCoreApplication::applicationDirPath()+"/matrix_background.png");
        if(!bg.isNull()) {
            QPixmap scaled=bg.scaled(size(),Qt::KeepAspectRatioByExpanding,Qt::SmoothTransformation);
            painter.setOpacity(0.55);
            painter.drawPixmap((width()-scaled.width())/2,(height()-scaled.height())/2,scaled);
            painter.setOpacity(1);
            painter.fillRect(rect(),QColor(7,12,23,80));
        }
    }
};

class MatrixLabWindow : public QMainWindow
{
    QComboBox *algorithmBox;
    QSpinBox *rowsBox;
    QSpinBox *colsBox;
    QSpinBox *sharedBox;
    QCheckBox *randomPBox;

    QPushButton *generateButton;
    QPushButton *runButton;
    QPushButton *compareButton;
    QPushButton *killButton;
    QProcess *workerProcess=nullptr;
    QTimer *chronometer=nullptr;
    QElapsedTimer wallClock;
    std::unique_ptr<QTemporaryDir> jobDir;
    bool comparing=false;
    bool cancelled=false;
    bool allCorrect=true;
    Matrix reference;
    int currentJob=-1;
    int selectedJob=-1;

    QPlainTextEdit *codeEditor;

    QTableWidget *tableA;
    QTableWidget *tableB;
    QTableWidget *tableC;
    QTableWidget *resultsTable;

    QLabel *timeLabel;
    QLabel *statusLabel;
    QLabel *dimensionLabel;
    QLabel *algorithmLabel;

    PerformanceChart *chart;

    Matrix A,B,C;

    int sharedDimension=0;
    double times[ALGORITHM_COUNT] = {};
    bool busy=false;

    QWidget* panel()
    {
        QWidget *w=new QWidget;
        w->setObjectName("panel");
        return w;
    }

    QLabel* heading(const QString &text)
    {
        QLabel *w=new QLabel(text);
        w->setObjectName("sectionTitle");
        return w;
    }

    void setBusy(bool value)
    {
        busy=value;

        generateButton->setEnabled(!value);
        runButton->setEnabled(!value);
        compareButton->setEnabled(!value);
        killButton->setEnabled(value);
        algorithmBox->setEnabled(!value);
        rowsBox->setEnabled(!value);
        colsBox->setEnabled(!value);
        sharedBox->setEnabled(!value);
        randomPBox->setEnabled(!value);
    }

    void displayMatrix(QTableWidget *table,const Matrix &M)
    {
        table->setUpdatesEnabled(false);
        table->clearContents();

        int rows=std::min(8,(int)M.size());
        int cols=rows?std::min(8,(int)M[0].size()):0;

        table->setRowCount(rows);
        table->setColumnCount(cols);

        for (int i=0;i<rows;i++) {
            for (int j=0;j<cols;j++) {
                auto *item=new QTableWidgetItem(
                    QString::number(M[i][j])
                    );

                item->setTextAlignment(Qt::AlignCenter);
                table->setItem(i,j,item);
            }
        }

        table->horizontalHeader()->
            setSectionResizeMode(QHeaderView::ResizeToContents);

        table->verticalHeader()->
            setSectionResizeMode(QHeaderView::ResizeToContents);

        table->setUpdatesEnabled(true);
    }

    void updateCode() {
        codeEditor->setPlainText(algorithmSource(algorithmBox->currentIndex()));
        codeEditor->verticalScrollBar()->setValue(0);
        codeEditor->horizontalScrollBar()->setValue(0);
    }

    void updateResults() {
        auto names=algorithmNames();
        for(int i=0;i<ALGORITHM_COUNT;i++) {
            resultsTable->setItem(i,0,new QTableWidgetItem(QString("%1 - %2").arg(i+1).arg(names[i])));
            resultsTable->setItem(i,1,new QTableWidgetItem(times[i]>=0?QString::number(times[i],'f',4):"--"));
            resultsTable->setItem(i,2,new QTableWidgetItem(times[0]>0&&times[i]>0?QString::number(times[0]/times[i],'f',2)+"x":"--"));
        }
        chart->setTimes(times);
    }

    void generateMatrices()
    {
        int m=rowsBox->value();
        int n=colsBox->value();

        // A is m x p.
        // B is p x n.
        // C is m x n.
        //
        // p is randomly selected from 1 to 10,000.

        int p=randomPBox->isChecked()
                    ? QRandomGenerator::global()->bounded(1,10001)
                    : sharedBox->value();

        // Warn before allocating exceptionally large inputs.
        long long elements=
            (long long)m*p+(long long)p*n+(long long)m*n;
        if (elements>250000000LL) {
            QMessageBox::warning(this,"Memory limit",
                                 "This matrix size would require more than 1 GB just for A, B and C. "
                                 "Choose smaller dimensions. The 10,000 dimension controls remain available.");
            return;
        }

        if (elements>25000000LL) {
            auto choice=QMessageBox::warning(
                this,
                "Large matrices",
                QString(
                    "A will be %1 x %2 and B will be %2 x %3.\n"
                    "These matrices contain %4 million integers "
                    "in total and may require substantial memory.\n\n"
                    "Generate them?"
                    )
                    .arg(m).arg(p).arg(n)
                    .arg(elements/1000000.0,0,'f',1),
                QMessageBox::Yes|QMessageBox::No,
                QMessageBox::No
                );

            if (choice!=QMessageBox::Yes)
                return;
        }

        sharedDimension=p;

        A.assign(m,vector<int>(p));
        B.assign(p,vector<int>(n));
        C.clear();

        for (auto &row:A)
            for (int &value:row)
                value=QRandomGenerator::global()->
                        bounded(1,101);

        for (auto &row:B)
            for (int &value:row)
                value=QRandomGenerator::global()->
                        bounded(1,101);

        displayMatrix(tableA,A);
        displayMatrix(tableB,B);
        displayMatrix(tableC,C);

        dimensionLabel->setText(
            QString("A: %1 x %2     B: %2 x %3     C: %1 x %3")
                .arg(m).arg(p).arg(n)
            );

        timeLabel->setText("-- ms");
        statusLabel->setText("Status: Ready");

        for (double &value:times)
            value=-1;

        updateResults();
    }

    bool confirmRun(bool compare)
    {
        if (A.empty())
            return false;

        int m=(int)A.size();
        int n=(int)B[0].size();
        int p=sharedDimension;

        int padded=matrixlab::nextPowerOfTwo(std::max({m,p,n}));

        const int selection=algorithmBox->currentIndex();
        const bool paddedAlgorithm=(selection==3||selection==4||selection==10||selection==11);
        const bool recursiveAlgorithm=(selection==2||selection==9||paddedAlgorithm||
                                         selection==5||selection==6||selection==12||selection==13);

        if(compare && std::max({m,p,n})>128) {
            QMessageBox::warning(this,"Compare All size limit",
                                 "Compare All executes 14 variants, including the original "
                                 "unoptimized m x p x n recursion. Choose dimensions at most "
                                 "128 for a complete comparison, or run one algorithm at a time.");
            return false;
        }
        if(paddedAlgorithm && padded>8192) {
            QMessageBox::warning(this,"Padding memory limit",
                                 "The padded Strassen versions require more than 8192 x 8192 "
                                 "elements and are disabled to prevent out-of-memory crashes.");
            return false;
        }
        if((recursiveAlgorithm||compare) && (padded>=512 ||
                                                static_cast<long double>(m)*p*n>100000000.0L)) {
            if(QMessageBox::warning(this,"Large recursive calculation",
                                     QString("Dimensions %1 x %2 x %3 may need substantial CPU/GPU "
                                             "time and memory. Padded methods use %4 x %4.\n\nContinue?")
                                         .arg(m).arg(p).arg(n).arg(padded),
                                     QMessageBox::Yes|QMessageBox::No,QMessageBox::No)!=QMessageBox::Yes)
                return false;
        }

        long double operations=
            (long double)m*p*n;

        if (operations>300000000.0L) {
            return QMessageBox::warning(
                       this,
                       "Long calculation",
                       "This multiplication may require hundreds "
                       "of millions or billions of operations.\n\n"
                       "Continue?",
                       QMessageBox::Yes|QMessageBox::No,
                       QMessageBox::No
                       )==QMessageBox::Yes;
        }

        return true;
    }

    QString clockText(double ms) const {
        qint64 total=qint64(ms);
        qint64 minutes=total/60000;
        qint64 seconds=(total/1000)%60;
        qint64 milli=total%1000;
        return QString("%1 min  %2 sec  %3 ms").arg(minutes).arg(seconds,2,10,QChar('0')).arg(milli,3,10,QChar('0'));
    }
    void startJob(int index) {
        currentJob=index;
        jobDir=std::make_unique<QTemporaryDir>();
        if(!jobDir->isValid()) { setBusy(false); statusLabel->setText("Cannot create temporary directory");return; }
        QString input=jobDir->filePath("input.bin"),output=jobDir->filePath("output.bin");
        QFile f(input);
        if(!f.open(QIODevice::WriteOnly)) {setBusy(false);statusLabel->setText("Cannot create input file");return;}
        QDataStream stream(&f);stream.setVersion(QDataStream::Qt_6_0);
        stream << qint32(index) << qint32(A.size()) << qint32(sharedDimension) << qint32(B[0].size());
        if(!writeMatrix(stream,A)||!writeMatrix(stream,B)) {setBusy(false);statusLabel->setText("Input write failed");return;}
        f.close();
        workerProcess=new QProcess(this);
        QProcess *process=workerProcess;
        connect(process,&QProcess::finished,this,[this,process,output](int exitCode,QProcess::ExitStatus exitStatus){
            if(workerProcess!=process) {process->deleteLater();return;}
            workerProcess=nullptr;
            process->deleteLater();
            chronometer->stop();
            if(cancelled) {setBusy(false);statusLabel->setText("Status: Stopped by user");return;}
            if(exitStatus!=QProcess::NormalExit||exitCode!=0) {
                QString error=QString("Worker failed (code %1)").arg(exitCode);
                QFile ef(output+".error");if(ef.open(QIODevice::ReadOnly)) error+="\n"+QString::fromUtf8(ef.readAll());
                setBusy(false);statusLabel->setText("Status: "+error);return;
            }
            QFile f(output);if(!f.open(QIODevice::ReadOnly)) {setBusy(false);statusLabel->setText("Result file missing");return;}
            QDataStream in(&f);in.setVersion(QDataStream::Qt_6_0);
            double ms; qint32 m,n;in >> ms >> m >> n;
            if(m!=(int)A.size()||n!=(int)B[0].size()) {setBusy(false);statusLabel->setText("Invalid result dimensions");return;}
            Matrix result(m,vector<int>(n));
            if(!readMatrix(in,result)) {setBusy(false);statusLabel->setText("Incomplete result file");return;}
            times[currentJob]=ms;
            if(comparing) {
                if(currentJob==0) reference=result;
                else if(result!=reference) allCorrect=false;
            }
            if(!comparing||currentJob==selectedJob) {
                C=std::move(result);displayMatrix(tableC,C);
            }
            timeLabel->setText(clockText(ms));
            algorithmLabel->setText("Algorithm: "+algorithmNames().at(currentJob));
            updateResults();
            if(comparing && currentJob+1<ALGORITHM_COUNT) {
                startJob(currentJob+1);
            } else {
                setBusy(false);
                statusLabel->setText(comparing ? (allCorrect ? "Status: All results match" : "Status: WARNING - results differ") : "Status: Completed");
                comparing=false;
            }
        });
        connect(process,&QProcess::errorOccurred,this,[this,process](QProcess::ProcessError){
            if(workerProcess==process && process->state()==QProcess::NotRunning) {
                chronometer->stop();setBusy(false);
                statusLabel->setText("Status: Could not start worker: "+process->errorString());
            }
        });
        wallClock.start();
        chronometer->start(40);
        statusLabel->setText(QString("Status: Running %1 of %2 - %3")
                                 .arg(index+1).arg(ALGORITHM_COUNT).arg(algorithmNames().at(index)));
        process->start(QCoreApplication::applicationFilePath(),QStringList{"--matrix-worker",input,output});
    }
    void runSelected() {
        if(busy||!confirmRun(false)) return;
        cancelled=false;comparing=false;selectedJob=algorithmBox->currentIndex();
        setBusy(true);startJob(selectedJob);
    }
    void compareAll() {
        if(busy||!confirmRun(true)) return;
        cancelled=false;comparing=true;allCorrect=true;reference.clear();
        selectedJob=algorithmBox->currentIndex();
        for(double &t:times)t=-1;
        updateResults();setBusy(true);startJob(0);
    }
    void killRun() {
        if(!busy)return;
        cancelled=true;
        if(workerProcess) workerProcess->kill();
        chronometer->stop();
        statusLabel->setText("Status: Stopping current algorithm...");
    }

    // Keep the original fixed layout. A panel temporarily occupies a full-screen
    // window when its maximize button is clicked, then returns to its exact slot.
    void addMaximizeControl(QWidget *panelWidget, QVBoxLayout *panelLayout,
                            const QString &panelTitle) {
        auto *button=new QPushButton("Maximize");
        button->setToolTip("Maximize this panel; click Restore to return it to its original place");
        button->setMaximumWidth(105);
        auto *bar=new QHBoxLayout;
        bar->addStretch();
        bar->addWidget(button);
        panelLayout->insertLayout(0,bar);
        connect(button,&QPushButton::clicked,this,[this,panelWidget,button,panelTitle]() {
            if(button->property("maximizedDialog").value<QObject*>()) {
                auto *dialog=qobject_cast<QDialog*>(button->property("maximizedDialog").value<QObject*>());
                if(dialog) dialog->close();
                return;
            }
            QWidget *originalParent=panelWidget->parentWidget();
            if(!originalParent) return;
            QSplitter *splitter=qobject_cast<QSplitter*>(originalParent);
            QLayout *originalLayout=originalParent->layout();
            auto *placeholder=new QWidget;
            placeholder->setMinimumSize(0,0);
            bool replaced=false;
            if(splitter) {
                const int index=splitter->indexOf(panelWidget);
                if(index>=0) { splitter->replaceWidget(index,placeholder); replaced=true; }
            } else if(originalLayout) {
                replaced=(originalLayout->replaceWidget(panelWidget,placeholder)!=nullptr);
            }
            if(!replaced) {delete placeholder;return;}
            auto *dialog=new QDialog(this,Qt::Window);
            dialog->setWindowTitle("MatrixLab — "+panelTitle);
            dialog->setAttribute(Qt::WA_DeleteOnClose);
            auto *dialogLayout=new QVBoxLayout(dialog);
            dialogLayout->setContentsMargins(5,5,5,5);
            dialogLayout->addWidget(panelWidget);
            button->setText("Restore");
            button->setProperty("maximizedDialog",QVariant::fromValue<QObject*>(dialog));
            connect(dialog,&QDialog::finished,this,[panelWidget,button,placeholder,splitter,originalLayout,originalParent](int) {
                if(auto *l=panelWidget->parentWidget()->layout()) l->removeWidget(panelWidget);
                panelWidget->setParent(originalParent);
                if(splitter) {
                    int index=splitter->indexOf(placeholder);
                    if(index>=0) splitter->replaceWidget(index,panelWidget);
                } else if(originalLayout) {
                    originalLayout->replaceWidget(placeholder,panelWidget);
                }
                placeholder->deleteLater();
                button->setText("Maximize");
                button->setProperty("maximizedDialog",QVariant::fromValue<QObject*>(nullptr));
                panelWidget->show();
            });
            dialog->showMaximized();
        });
    }

    void buildInterface()
    {
        // The whole dashboard scrolls as one unit when the available desktop
        // is smaller than the panels' combined minimum sizes. This prevents
        // panels from drawing on top of each other after main-window resizing.
        auto *dashboardScroll=new QScrollArea(this);
        dashboardScroll->setWidgetResizable(true);
        dashboardScroll->setFrameShape(QFrame::NoFrame);
        dashboardScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
        dashboardScroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
        QWidget *central=new MatrixBackground;
        central->setMinimumSize(1300, 740);
        dashboardScroll->setWidget(central);
        setCentralWidget(dashboardScroll);
        QVBoxLayout *main=new QVBoxLayout(central);
        main->setSizeConstraint(QLayout::SetDefaultConstraint);
        main->setContentsMargins(12,12,12,12);
        main->setSpacing(10);

        // TOP TOOLBAR

        QHBoxLayout *toolbar=new QHBoxLayout;

        toolbar->addWidget(new QLabel("Algorithm:"));

        algorithmBox=new QComboBox;
        const QStringList names=algorithmNames();
        for(int i=0;i<names.size();++i)
            algorithmBox->addItem(QString("%1 - %2").arg(i+1).arg(names[i]));

        algorithmBox->setMinimumWidth(205);
        toolbar->addWidget(algorithmBox);

        toolbar->addSpacing(12);
        toolbar->addWidget(new QLabel("C Rows:"));

        rowsBox=new QSpinBox;
        rowsBox->setRange(1,10000);
        rowsBox->setValue(4);
        rowsBox->setMinimumWidth(85);
        toolbar->addWidget(rowsBox);

        toolbar->addWidget(new QLabel("C Columns:"));

        colsBox=new QSpinBox;
        colsBox->setRange(1,10000);
        colsBox->setValue(4);
        colsBox->setMinimumWidth(85);
        toolbar->addWidget(colsBox);
        toolbar->addWidget(new QLabel("Shared p:"));
        sharedBox=new QSpinBox;
        sharedBox->setRange(1,10000);
        sharedBox->setValue(16);
        sharedBox->setMinimumWidth(85);
        toolbar->addWidget(sharedBox);
        randomPBox=new QCheckBox("Random p");
        randomPBox->setChecked(false);
        toolbar->addWidget(randomPBox);

        generateButton=new QPushButton("Generate Random");
        runButton=new QPushButton("Run");
        compareButton=new QPushButton("Compare All");
        killButton=new QPushButton("Stop");
        killButton->setObjectName("killButton");
        killButton->setEnabled(false);

        runButton->setObjectName("runButton");

        toolbar->addWidget(generateButton);
        toolbar->addWidget(runButton);
        toolbar->addWidget(compareButton);
        toolbar->addWidget(killButton);
        toolbar->addStretch();

        main->addLayout(toolbar);

        dimensionLabel=new QLabel;
        dimensionLabel->setObjectName("dimensions");
        main->addWidget(dimensionLabel);

        // UPPER SECTION

        QSplitter *splitter=new QSplitter(Qt::Horizontal);

        QWidget *codePanel=panel();
        QVBoxLayout *codeLayout=new QVBoxLayout(codePanel);

        QTabWidget *tabs=new QTabWidget;

        QWidget *codeTab=new QWidget;
        QVBoxLayout *codeTabLayout=new QVBoxLayout(codeTab);

        codeEditor=new QPlainTextEdit;
        codeEditor->setReadOnly(true);
        codeEditor->setLineWrapMode(
            QPlainTextEdit::NoWrap
            );

        codeEditor->setFont(QFont("Consolas",10));
        codeEditor->setHorizontalScrollBarPolicy(
            Qt::ScrollBarAsNeeded
            );
        codeEditor->setVerticalScrollBarPolicy(
            Qt::ScrollBarAsNeeded
            );

        codeTabLayout->addWidget(codeEditor);
        tabs->addTab(codeTab,"Code");

        QWidget *overviewTab=new QWidget;
        QVBoxLayout *overviewLayout=
            new QVBoxLayout(overviewTab);

        QLabel *overview=new QLabel(
            "MatrixLab\n\n"
            "C dimensions are selected independently.\n"
            "A and B share the chosen (or random) inner dimension.\n\n"
            "The code tab displays your complete "
            "multiplication functions.\n\n"
            "Compare All benchmarks seven CPU and seven CUDA algorithms on the same matrices. "
            "The padded Strassen variants use zero-padding; the others do not. "
            "Select a shared p or enable Random p."
            );

        overview->setWordWrap(true);
        overviewLayout->addWidget(overview);
        overviewLayout->addStretch();

        tabs->addTab(overviewTab,"Overview");

        addMaximizeControl(codePanel,codeLayout,"Source Code / Overview");
        codeLayout->addWidget(tabs);
        splitter->addWidget(codePanel);

        QWidget *right=new QWidget;
        QVBoxLayout *rightLayout=new QVBoxLayout(right);
        rightLayout->setContentsMargins(0,0,0,0);

        QHBoxLayout *inputs=new QHBoxLayout;

        QWidget *aPanel=panel();
        QVBoxLayout *aLayout=new QVBoxLayout(aPanel);
        addMaximizeControl(aPanel,aLayout,"Matrix A");
        aLayout->addWidget(heading("Matrix A (preview)"));

        tableA=new QTableWidget;
        tableA->setMinimumHeight(105);
        aPanel->setMinimumHeight(170);
        aLayout->addWidget(tableA);

        QWidget *bPanel=panel();
        QVBoxLayout *bLayout=new QVBoxLayout(bPanel);
        addMaximizeControl(bPanel,bLayout,"Matrix B");
        bLayout->addWidget(heading("Matrix B (preview)"));

        tableB=new QTableWidget;
        tableB->setMinimumHeight(105);
        bPanel->setMinimumHeight(170);
        bLayout->addWidget(tableB);

        inputs->addWidget(aPanel);
        inputs->addWidget(bPanel);
        rightLayout->addLayout(inputs);

        QHBoxLayout *resultRow=new QHBoxLayout;

        QWidget *cPanel=panel();
        QVBoxLayout *cLayout=new QVBoxLayout(cPanel);
        addMaximizeControl(cPanel,cLayout,"Result C");
        cLayout->addWidget(
            heading("Result C = A x B (preview)")
            );

        tableC=new QTableWidget;
        tableC->setMinimumHeight(105);
        cPanel->setMinimumHeight(170);
        cLayout->addWidget(tableC);

        resultRow->addWidget(cPanel,2);

        QWidget *timePanel=panel();
        QVBoxLayout *timeLayout=new QVBoxLayout(timePanel);
        addMaximizeControl(timePanel,timeLayout,"Execution Time");

        timeLayout->addWidget(heading("Execution Time"));

        timeLabel=new QLabel("-- ms");
        timeLabel->setObjectName("timeLabel");

        algorithmLabel=new QLabel("Algorithm: --");
        statusLabel=new QLabel("Status: Ready");
        statusLabel->setWordWrap(true);

        timeLayout->addWidget(timeLabel);
        timeLayout->addWidget(algorithmLabel);
        timeLayout->addWidget(statusLabel);
        timeLayout->addStretch();

        resultRow->addWidget(timePanel,1);
        rightLayout->addLayout(resultRow);

        splitter->addWidget(right);
        splitter->setStretchFactor(0,1);
        splitter->setStretchFactor(1,1);

        splitter->setMinimumHeight(350);
        main->addWidget(splitter,5);

        // BOTTOM SECTION

        QHBoxLayout *bottom=new QHBoxLayout;

        QWidget *chartPanel=panel();
        QVBoxLayout *chartLayout=
            new QVBoxLayout(chartPanel);
        addMaximizeControl(chartPanel,chartLayout,"Performance Comparison");

        chartLayout->addWidget(
            heading("Performance Comparison")
            );

        chart=new PerformanceChart;
        auto *chartScroll=new QScrollArea;
        chartScroll->setWidgetResizable(true);
        chartScroll->setFrameShape(QFrame::NoFrame);
        chartScroll->setWidget(chart);
        chartScroll->setMinimumHeight(200);
        chartLayout->addWidget(chartScroll);

        bottom->addWidget(chartPanel,1);

        QWidget *summaryPanel=panel();
        QVBoxLayout *summaryLayout=
            new QVBoxLayout(summaryPanel);
        addMaximizeControl(summaryPanel,summaryLayout,"Results Summary");

        summaryLayout->addWidget(
            heading("Results Summary")
            );

        resultsTable=new QTableWidget(ALGORITHM_COUNT,3);
        resultsTable->setHorizontalHeaderLabels({
            "Algorithm ID / Name",
            "Execution Time (ms)",
            "Speedup"
        });

        resultsTable->horizontalHeader()->
            setSectionResizeMode(QHeaderView::Stretch);

        resultsTable->verticalHeader()->setVisible(false);

        summaryLayout->addWidget(resultsTable);
        bottom->addWidget(summaryPanel,1);

        main->addLayout(bottom,4);

        updateCode();
    }

    void applyTheme()
    {
        setStyleSheet(R"STYLE(
            QMainWindow, QWidget {
                background-color:#151a23;
                color:#e5e7eb;
                font-family:"Segoe UI";
                font-size:13px;
            }

            QPushButton#killButton { background-color:#741d2c; border:2px solid #ef4444; font-weight:bold; }
            QWidget#panel {
                background-color:#1d2430;
                border:1px solid #394454;
                border-radius:8px;
            }

            QLabel#sectionTitle {
                font-size:14px;
                font-weight:bold;
                padding:5px;
            }

            QLabel#dimensions {
                color:#93c5fd;
                font-weight:bold;
                padding:5px;
            }

            QLabel#timeLabel {
                color:#4ade80;
                font-size:28px;
                font-weight:bold;
                padding:12px;
            }

            QPushButton {
                background-color:#293344;
                border:1px solid #465366;
                border-radius:6px;
                padding:9px 14px;
            }

            QPushButton:hover {
                background-color:#39475d;
            }

            QPushButton:disabled {
                color:#6b7280;
            }

            QPushButton#runButton {
                background-color:#17452d;
                border:1px solid #22c55e;
            }

            QComboBox,QSpinBox {
                background-color:#242d3b;
                border:1px solid #465366;
                border-radius:6px;
                padding:7px;
            }

            QComboBox QAbstractItemView {
                background-color:#242d3b;
                color:white;
                selection-background-color:#365478;
            }

            QPlainTextEdit {
                background-color:#171c26;
                color:#dbeafe;
                border:1px solid #394454;
                padding:8px;
            }

            QTableWidget {
                background-color:#171d27;
                color:#e5e7eb;
                gridline-color:#394454;
                border:1px solid #394454;
            }

            QHeaderView::section {
                background-color:#2a3545;
                color:#e5e7eb;
                border:1px solid #394454;
                padding:5px;
            }

            QTabWidget::pane {
                border:1px solid #394454;
            }

            QTabBar::tab {
                background-color:#222b39;
                padding:8px 18px;
                border:1px solid #394454;
            }

            QTabBar::tab:selected {
                background-color:#294d70;
            }

            QSplitter::handle {
                background-color:#394454;
            }
        )STYLE");
    }

public:
    MatrixLabWindow()
    {
        setWindowTitle(
            "MatrixLab - Matrix Multiplication Benchmark"
            );

        resize(1650,1100);

        buildInterface();
        applyTheme();

        connect(generateButton,&QPushButton::clicked,
                this,[this](){generateMatrices();});

        connect(runButton,&QPushButton::clicked,
                this,[this](){runSelected();});

        connect(compareButton,&QPushButton::clicked,
                this,[this](){compareAll();});
        connect(killButton,&QPushButton::clicked,this,[this](){killRun();});
        chronometer=new QTimer(this);
        connect(chronometer,&QTimer::timeout,this,[this](){if(busy) timeLabel->setText(clockText(wallClock.elapsed()));});

        connect(algorithmBox,
                &QComboBox::currentIndexChanged,
                this,[this](int){updateCode();});

        auto markChanged=[this](int) {
            statusLabel->setText(
                "Status: Dimensions changed - click Generate Random"
                );
        };

        connect(rowsBox,
                &QSpinBox::valueChanged,
                this,markChanged);

        connect(colsBox,
                &QSpinBox::valueChanged,
                this,markChanged);

        connect(sharedBox,&QSpinBox::valueChanged,this,markChanged);
        connect(randomPBox,&QCheckBox::toggled,this,[this](bool){
            statusLabel->setText("Status: Shared dimension mode changed - click Generate Random");
        });
        generateMatrices();
    }
};

// ============================================================
// MAIN
// ============================================================

int main(int argc,char *argv[])
{
    QApplication app(argc,argv);
    if(argc==4 && QString::fromLocal8Bit(argv[1])=="--matrix-worker")
        return matrixWorker(QString::fromLocal8Bit(argv[2]),QString::fromLocal8Bit(argv[3]));

    MatrixLabWindow window;
    window.show();

    return app.exec();
}
