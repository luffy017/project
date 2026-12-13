// Stage 9: builds the academic report. Metric tables are read from the pipeline outputs.
const fs=require('fs'), path=require('path'), D=require('docx');
const R=path.join(__dirname,'..'), S=R+'/reports/stage_outputs/';
const m=JSON.parse(fs.readFileSync(S+'metrics.json'));
const c=m.classifier, g=m.regressor, f=(x,d=3)=>x.toFixed(d), pc=x=>(100*x).toFixed(1)+'%', usd=x=>'$'+(x/1e6).toFixed(1)+'M';
const kids=[];
const H=(t,l=1)=>kids.push(new D.Paragraph({heading:l==1?D.HeadingLevel.HEADING_1:D.HeadingLevel.HEADING_2,text:t}));
const P=t=>kids.push(new D.Paragraph({text:t}));
const B=a=>a.forEach(t=>kids.push(new D.Paragraph({text:t,numbering:{reference:'b',level:0}})));
const T=rows=>{const n=rows[0].length, first=2800, w=[first,...Array(n-1).fill(Math.floor((9360-first)/(n-1)))];
  kids.push(new D.Table({width:{size:w.reduce((a,b)=>a+b),type:'dxa'},columnWidths:w,rows:rows.map((r,i)=>new D.TableRow({tableHeader:i==0,
  children:r.map((v,j)=>new D.TableCell({width:{size:w[j],type:'dxa'},margins:{left:80,right:80,top:40,bottom:40},shading:i==0?{fill:'D9E2F3',type:'clear'}:undefined,
  children:[new D.Paragraph({children:[new D.TextRun({text:String(v),size:18,bold:i==0})]})]}))}))}));P('');};
let fig=0;
const F=(name,cap)=>{const b=fs.readFileSync(R+'/reports/figures/'+name+'.png'), w=b.readUInt32BE(16), h=b.readUInt32BE(20), W=Math.min(600,600*w/h*1.2);
  kids.push(new D.Paragraph({keepNext:true,alignment:'center',children:[new D.ImageRun({type:'png',data:b,transformation:{width:W,height:W*h/w}})]}));
  kids.push(new D.Paragraph({alignment:'center',children:[new D.TextRun({text:`Figure ${++fig}. ${cap}`,italics:true,size:18})]}));};

kids.push(new D.Paragraph({heading:D.HeadingLevel.TITLE,text:'What Makes a Movie Successful? Predicting Movie Success Before Release Using Two CatBoost Models'}));
H('Abstract');
P(`This study predicts, from information normally available before release, whether a film will earn more than twice its production budget (classification) and how much revenue it will earn (regression). It uses the TMDB 5000 dataset and a strictly chronological split. On ${m.n.test} later films, the CatBoost classifier reached a ROC AUC of ${f(c.test.roc_auc)} (95% bootstrap interval ${f(m.ci95.roc_auc[0])} to ${f(m.ci95.roc_auc[1])}). The CatBoost regressor reached an R² of ${f(g.test.r2_log)} on log revenue (${f(m.ci95.r2_log[0])} to ${f(m.ci95.r2_log[1])}), against ${f(g.baseline_budget_only.r2_log)} for a budget-only baseline. Revenue is moderately predictable before release; commercial success relative to budget is considerably harder.`);
H('1. Introduction and research questions');
P('Film investment decisions are made before audiences have responded. Three questions guide the study:');
B(['Can commercial success be predicted from pre-release information?','How accurately can box-office revenue be estimated?','Which characteristics do the models associate with success?']);
H('2. Data and cleaning');
P('The movies file (4,803 rows, 20 columns) and the credits file (4,803 rows, 4 columns) were joined one-to-one on the movie ID. Release dates run from September 1916 to February 2017.');
T([['Cleaning step','Count'],...fs.readFileSync(S+'stage2_cleaning_log.csv','utf8').trim().split('\n').slice(1).map(l=>{const i=l.lastIndexOf(',');return [l.slice(0,i).replace(/"/g,''),l.slice(i+1)]})]);
P('Zeros in budget and revenue denote missing information. Values below $10,000 were also treated as missing, because the file contains entries such as single-digit or two-digit amounts for commercial releases. This threshold is a judgement and may discard a few genuine micro-budget films. A zero runtime was set to missing, which CatBoost handles natively. Films without both budget and revenue cannot be labelled and were not modelled, although those with revenue still contribute to track records.');
H('3. Exploratory analysis');
P('Charts that relate features to outcomes use only the training period, so that the test data did not inform modelling choices. (The Stage 1 audit did look at whole-dataset summaries, including the overall success rate, when the success definition was chosen.)');
F('01_films_per_year','Coverage is concentrated in recent decades.');
F('02_money_distributions','Budget and revenue are strongly skewed, which motivates the log scale.');
F('03_budget_vs_revenue','Revenue rises with budget, but the spread around the 2x line is wide.');
F('04_success_by_genre','Horror and Music have the highest training success rates; History the lowest.');
F('05_success_by_month','Success rates peak around early summer and December, and are lowest in September.');
F('06_success_by_budget','The lowest budget fifth has the highest success rate.');
F('07_correlation','Budget correlates with revenue (0.63) but slightly negatively with success (-0.14).');
P('The high success rate of low-budget films should be read cautiously: small films that failed are probably less likely to have recorded revenue.');
H('4. Methodology');
H('4.1 Target definitions',2);
P('Success is revenue strictly greater than twice the budget. The multiple is a common rule of thumb for covering marketing costs and the exhibitors’ share; it is not a measure of profit. The regressor predicts the natural logarithm of revenue. Exponentiating its output gives a typical (roughly median) revenue, not the mathematical expectation.');
H('4.2 Leakage control',2);
B(['Popularity, vote count and vote average are excluded because they accumulate after release.',
'Homepage and status reflect the time of data collection. Keywords are crowd-added at unknown times. All three are excluded.',
'Cast-list and crew-list lengths are not used, since documentation tends to grow with a film’s success.',
'Track records use only films released at least 180 days before the predicted film. The lag allows earlier outcomes to be known.',
'CatBoost’s has_time option keeps its categorical encodings in chronological order.',
'Validation and test films are never used to fit the model that is evaluated on the test set, apart from validation films joining the training data for the final refit. Track records for a test film may include earlier test-period outcomes, as they would in real use.']);
H('4.3 Features',2);
P(`There are ${m.n_features} features: budget, runtime, budget relative to the median of the previous 200 budgeted films (a rough inflation control), release year, month and weekday, original language, first listed director, first-billed actor, counts of genres, companies, countries and languages, a US-production flag, 18 genre indicators, and prior film count, mean log revenue and success rate for directors, the top five cast and production companies.`);
H('4.4 Split, tuning and baselines',2);
T([['Part','Films','From','To','Success rate'],...['train','val','test'].map(k=>{const l=fs.readFileSync(S+'stage3_split_summary.csv','utf8').split('\n').find(x=>x.startsWith(k+',')).split(',');return [k,l[1],l[2].slice(0,10),l[3].slice(0,10),pc(+l[4])]})]);
P('Each model was tuned with 40 Optuna (TPE) trials, fitting on the training part and scoring on validation (log loss for the classifier, RMSE for the regressor), with early stopping. The classification threshold was chosen on validation by balanced accuracy. The models were then refitted on training plus validation data with fixed settings and evaluated on the test part. Baselines are a constant prediction, logistic or ridge regression on the numeric features, and budget-only regression.');
T([['Hyperparameter','Classifier','Regressor'],...Object.keys(c.params).map(k=>[k,+c.params[k].toPrecision(3),+g.params[k].toPrecision(3)])]);
H('5. Results');
H('5.1 Classification (test)',2);
const ck=[['ROC AUC','roc_auc'],['PR AUC','pr_auc'],['Accuracy','accuracy'],['Balanced accuracy','balanced_accuracy'],['Precision','precision'],['Recall','recall'],['F1','f1'],['Brier (lower is better)','brier']];
T([['Metric','CatBoost','Logistic','Constant','CatBoost validation'],...ck.map(([n,k])=>[n,f(c.test[k]),f(c.baseline_logistic[k]),f(c.baseline_majority[k]),f(c.validation[k])])]);
P(`The decision threshold is ${f(c.threshold,2)}. The classifier ranks films better than both baselines, but the gain is modest: accuracy is ${pc(c.test.accuracy)} against ${pc(c.baseline_majority.accuracy)} for always predicting success. The constant predictor even has a higher F1, because most test films are successful; F1 alone would therefore mislead here. No significance test was run against logistic regression.`);
H('5.2 Regression (test)',2);
const rk=[['R² (log)','r2_log',f],['RMSE (log)','rmse_log',f],['MAE (log)','mae_log',f],['R² (dollars)','r2_usd',f],['Mean abs. error','mae_usd',usd],['Median abs. error','median_ae_usd',usd]];
T([['Metric','CatBoost','Budget only','Ridge','Median'],...rk.map(([n,k,h])=>[n,h(g.test[k]),h(g.baseline_budget_only[k]),h(g.baseline_ridge[k]),h(g.baseline_median[k])])]);
P(`CatBoost has the best log-scale and mean dollar errors. Absolute errors remain large: the median error is ${usd(g.test.median_ae_usd)}. An 80% interval built from validation residuals covered ${pc(g.test_interval_coverage)} of test films. It has a constant width in log units, so it does not reflect that some films are harder than others.`);
F('08_model_evaluation','ROC, precision-recall, confusion matrix and predicted against actual revenue. Very low earners are usually overpredicted.');
H('5.3 Value of track records',2);
P(`Refitting without track-record and person-name features, with the same hyperparameters, changed classifier ROC AUC from ${f(c.test.roc_auc)} to ${f(m.ablation_no_history.roc_auc)} and regressor R² from ${f(g.test.r2_log)} to ${f(m.ablation_no_history.r2_log)}. This diagnostic suggests that history helps predict success relative to budget but adds little to revenue estimates.`);
H('6. SHAP analysis: what is associated with success?');
F('09_shap_classifier','Classifier: company success record, director, lead actor and budget matter most.');
F('10_shap_dependence_classifier','Classifier dependence for its leading non-categorical features.');
F('09_shap_regressor','Regressor: budget and relative budget dominate.');
F('10_shap_dependence_regressor','Regressor dependence plots.');
B(['A stronger company success record raises the predicted chance of success.',
'Higher budgets raise predicted revenue but, overall, lower the predicted chance of doubling the budget.',
'The Horror indicator tends to raise the success score.',
'Director and lead-actor identity matter, but colours for categorical features in SHAP plots carry no order.',
'Release weekday lowers the score for later weekdays. This may reflect release conventions that differ across countries and eras, or date recording; it was not investigated and should not be taken as advice.']);
P('SHAP explains model behaviour, not causal effects. Raising a budget or changing a release day would not necessarily change a real film’s outcome.');
H('7. Application');
P('A Streamlit application accepts a film description and returns the success probability, verdict, typical revenue, approximate 80% range and main SHAP contributions. It shares the feature code with training. Nine automated tests cover leakage columns, split order, training and application feature parity, independence from future films, both models, unusual inputs and the application itself.');
H('8. Limitations');
B(['Selection bias: only films with reported budget and revenue are modelled.',
'The data ends in early 2017, and the deployed models were fitted on films released before the test period. Present-day predictions are extrapolations.',
'No marketing spend, screen counts, competition, franchise status or inflation index is available.',
'Budget, cast, companies and runtime are final recorded values, which can differ from pre-release values.',
'Names are matched as text, so different people sharing a name are merged.',
'The test period has a higher success rate (62.4%) than training, indicating drift or changing data coverage.',
'Hyperparameters were selected on a single validation period.']);
H('9. Conclusion and future work');
P('Pre-release data supports a useful but rough revenue estimate, driven mainly by budget, and only a modest ability to tell whether a film will double its budget. The models can help compare scenarios but should not decide investments. Future work should add marketing and release-scale data, franchise information and inflation adjustment, use rolling-origin validation, and collect newer films.');
H('References');
B(['Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. NeurIPS.',
'Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.',
'Akiba, T. et al. (2019). Optuna: a next-generation hyperparameter optimization framework. KDD.',
'TMDB 5000 Movie Dataset, derived from The Movie Database (TMDB).']);
H('Appendix: reproducing the results');
P('Install requirements.txt, run "python run_all.py", then "python -m pytest tests" and "streamlit run app/streamlit_app.py". Random seed: 42.');

const st=(s,b)=>({run:{font:'Calibri',size:s,bold:true,color:'1F3864'},paragraph:{spacing:{before:b,after:120},keepNext:true}});
const doc=new D.Document({styles:{default:{document:{run:{font:'Calibri',size:22},paragraph:{spacing:{after:120,line:264,lineRule:'auto'}}},title:st(36,0),heading1:st(28,240),heading2:st(24,160)}},
 numbering:{config:[{reference:'b',levels:[{level:0,format:'bullet',text:'•',alignment:'left',style:{paragraph:{indent:{left:720,hanging:360}}}}]}]},
 sections:[{properties:{page:{size:{width:12240,height:15840}}},footers:{default:new D.Footer({children:[new D.Paragraph({alignment:'center',children:[new D.TextRun({children:[D.PageNumber.CURRENT]})]})]})},children:kids}]});
D.Packer.toBuffer(doc).then(b=>fs.writeFileSync(R+'/reports/Movie_Success_Report.docx',b));
