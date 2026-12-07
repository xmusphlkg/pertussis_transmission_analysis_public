# Model and analysis equations

Equation numbers follow the supplementary methods (S1–S43) and supplementary table specifications (S44–S50). The state transitions and parameters are tabulated separately. [Table S8](../source_data/tables/tableS8.csv)

## Vaccination at a scheduled visit

$E$ is the eligible population at the visit. Standalone intranasal uptake $c_N$ is independent of Tdap uptake $c_T$ among the eligible states. In the coadministration scenario, the same $cE$ recipients receive both products.

$$
D_{\mathrm{Tdap}}=c_TE,\qquad\text{(S1)}
$$

$$
D_{\mathrm{nasal}}=c_NE,\qquad\text{(S2)}
$$

$$
N_{\mathrm{both}}=c_Tc_NE.\qquad\text{(S3)}
$$

## Age accounting

Each model bin $a$ contributes to four completed-age groups $g$ according to month-specific weights $w_{ag}$. Its population is $N_a$. The groups cover infants younger than one year, ages 1–9 and 10–19 years, and adults aged 20 years or older.

$$
\sum_g w_{ag}(t)=1,\qquad \sum_g\sum_{a=1}^{54}w_{ag}(t)N_a(t)=\sum_{a=1}^{54}N_a(t)=N(t).\qquad\text{(S4)}
$$

## Reported cases and symptomatic incidence

$O_{\mathrm{typ},a}$ and $O_{\mathrm{mild},a}$ are typical and mild symptomatic onsets, producing reported notifications $C_a^{\mathrm{rep}}$ and total symptomatic incidence $O_a^{\mathrm{sym}}$. $p(a)$ is the typical-course reporting probability and $r_{\mathrm{mild}}$ scales reporting for the mild course. The prospective reference diagnostic multiplier is one.

$$
C_a^{\mathrm{rep}}(t)=p(a)\left[O_{\mathrm{typ},a}(t)+r_{\mathrm{mild}}O_{\mathrm{mild},a}(t)\right],\qquad\text{(S5)}
$$

$$
O_a^{\mathrm{sym}}(t)=O_{\mathrm{typ},a}(t)+O_{\mathrm{mild},a}(t).\qquad\text{(S6)}
$$

## Transmission between age groups

$g(a)$ maps model bin $a$ to a contact group. $J_h$ is the infectious fraction in group $h$, weighted by relative mild infectiousness $\rho$ and by onward-transmission multiplier $v_j$ for nasal layer $j$. The contact matrices describe household and other contacts, with non-household contact multiplier $m(t)$. The force of infection includes seasonal forcing $s(t)$, age multiplier $c_a$ and importation $\iota(t)$. The transmission coefficient $q=R_0/[D_t\rho(C_{2019})]$ uses the typical infectious period and the spectral radius of the total 2019 contact matrix. $F_{X,aj}$ is infection flow from susceptible base state $X$ with relative susceptibility $\sigma_X$ and acquisition multiplier $u_j$. The unprotected layer has $u_0=v_0=1$.

$$
J_h(t)=\frac{\sum_{a:g(a)=h}\sum_{j=0}^{2}v_j[I_{t,aj}(t)+\rho I_{m,aj}(t)]}{N_h(t)}.\qquad\text{(S7)}
$$

$$
\lambda_a(t)=q\,s(t)c_a\sum_h\left[C^{\mathrm{home}}_{g(a)h}(t)+m(t)C^{\mathrm{other}}_{g(a)h}(t)\right]J_h(t)+\iota(t).\qquad\text{(S8)}
$$

$$
F_{X,aj}(t)=u_j\lambda_a(t)\sigma_X X_{aj}(t).\qquad\text{(S9)}
$$

## Clinical input

$R$ is the ratio of arithmetic mean bacterial-density area under the curve ($\mathrm{AUC}$) in the BPZE1 and placebo groups, including zero observations. The decomposition uses the proportion with a positive AUC and the group mean among those with positive AUC. The three profile anchors are the estimate and the two limits from 20,000 within-arm bootstrap replicates. [Trial supplementary data](https://doi.org/10.1038/s41541-026-01443-7)

$$
R=\frac{\overline{\mathrm{AUC}}_{\mathrm{BPZE1}}}{\overline{\mathrm{AUC}}_{\mathrm{placebo}}}=0.0569875.\qquad\text{(S10)}
$$

$$
R=\frac{\Pr(\mathrm{AUC}_{\mathrm{BPZE1}}>0)}{\Pr(\mathrm{AUC}_{\mathrm{placebo}}>0)}\times\frac{E(\mathrm{AUC}_{\mathrm{BPZE1}}\mid \mathrm{AUC}_{\mathrm{BPZE1}}>0)}{E(\mathrm{AUC}_{\mathrm{placebo}}\mid \mathrm{AUC}_{\mathrm{placebo}}>0)}.\qquad\text{(S11)}
$$

## Intranasal protection and waning

The assumed translation exponent $b$ maps the observed AUC ratio to residual transmission potential at day 90. Two sequential protected stages have total mean duration $D$ years and transition rate $\gamma_D$ per day. With $t$ in days and $z=2t/(365.25D)$, $P_1$, $P_2$ and $P_W$ are the two protected fractions and the fully waned fraction. $R_P$ is the combined residual multiplier in a protected state. An allocation $a$ of 0, 0.5 or 1 partitions protection between acquisition and onward transmission. S24 gives the reference profile with $b=a=0.5$ and $D=3$.

$$
T_{90}=R^b=\exp(b\log R),\qquad\text{(S12)}
$$

$$
\gamma_D=\frac{2}{365.25D}.\qquad\text{(S13)}
$$

$$
S_D(t)=\exp\left(-\frac{2t}{365.25D}\right)\left(1+\frac{2t}{365.25D}\right).\qquad\text{(S14)}
$$

$$
P_1(t)=e^{-z},\qquad\text{(S15)}
$$

$$
P_2(t)=ze^{-z},\qquad\text{(S16)}
$$

$$
P_W(t)=1-S_D(t).\qquad\text{(S17)}
$$

$$
R_P=\frac{T_{90}-[1-S_D(90)]}{S_D(90)}.\qquad\text{(S18)}
$$

$$
[1-S_D(90)]+S_D(90)R_P=T_{90}.\qquad\text{(S19)}
$$

$$
0\leq R_P\leq1,\qquad\text{(S20)}
$$

$$
1-S_D(90)\leq T_{90}\leq1.\qquad\text{(S21)}
$$

$$
m_{\mathrm{acquisition}}=R_P^a,\qquad\text{(S22)}
$$

$$
m_{\mathrm{onward}}=R_P^{1-a}.\qquad\text{(S23)}
$$

$$
T_{90}=0.238721,\qquad R_P=0.229395,\qquad m_{\mathrm{acquisition}}=m_{\mathrm{onward}}=0.478952.\qquad\text{(S24)}
$$

## Model fitting

The 21 transformed parameters $z$ are fitted per setting. Case totals $y_i$ follow a negative binomial observation model with expected count $\mu_i$ and dispersion. Annual age counts $\mathbf n_y$ follow a Dirichlet–multinomial model conditional on observed total $N_y$, predicted age proportions and concentration. The last term is the optimization-scale prior. Only intervals and years assigned to the fit enter the sums.

$$
\mathcal L(z)=-\sum_{i\in\mathcal I_{\mathrm{fit}}}\log f_{\mathrm{NB}}\!\left(y_i;\mu_i(z),k_i(z)\right)
-\sum_{y\in\mathcal Y_{\mathrm{fit}}}\log f_{\mathrm{DM}}\!\left(\mathbf n_y\mid N_y,\mathbf p_y(z),\kappa(z)\right)-\log p_z(z).\qquad\text{(S25)}
$$

## Matching adolescent cases

$G_A(x)$ and $G_O(x)$ are cumulative reported adolescent cases averted at protection strength $x$ under the acquisition and onward mechanisms. For each setting and horizon with two positive full-strength reductions, solve for each strength at common target $K$. Root selection uses adolescent outcomes.

$$
K=\frac{1}{2}\min\{G_A(1),G_O(1)\},\qquad\text{(S26)}
$$

$$
G_k(x_k)=K.\qquad\text{(S27)}
$$

## Health outcomes

The harmonized outcome sums infant years of life lost ($\mathrm{YLL}$) and all-age years lived with disability ($\mathrm{YLD}$). $w$ is the episode disability weight, $d$ its duration in years and $r$ the annual discount rate.

$$
H_{\mathrm{harmonized}}=\mathrm{YLL}_{<1}+\mathrm{YLD}_{\mathrm{all\ ages}}.\qquad\text{(S28)}
$$

$$
B_r(d)=\begin{cases}\dfrac{1-e^{-rd}}{r},&r>0,\\[6pt]d,&r=0,\end{cases}\qquad\text{(S29)}
$$

$$
\mathrm{YLD}_{\mathrm{episode}}=wB_r(d).\qquad\text{(S30)}
$$

## Discounting administrations and health losses

$A_{s,y}$ counts actual intranasal doses in strategy $s$ and calendar year $y$, with discounted dose total $N_s^{\mathrm{disc}}(H;r)$. $y_0$ is the introduction year and $H$ is follow-up in years. Month $m$ belongs to follow-up year $t_m=\lfloor m/12\rfloor$. For age stratum $a$ and course $\ell$, episode counts $c$, disability weights $w$, durations $d$, deaths $q$ and life expectancy $L$ determine $\mathrm{YLD}$ and $\mathrm{YLL}$. Annual discounting starts at introduction. Within-event discounting starts at onset or death.

$$
N_s^{\mathrm{disc}}(H;r)=\sum_{y=y_0}^{y_0+H-1}(1+r)^{-(y-y_0)}A_{s,y}.\qquad\text{(S31)}
$$

$$
B_r(u)=\int_0^u e^{-rv}\,dv=\frac{1-e^{-ru}}{r}\quad (r>0),\qquad\text{(S32)}
$$

$$
\mathrm{YLD}_s(H)=\sum_{m=0}^{12H-1}(1+r)^{-t_m}\sum_{a,\ell}c_{sma\ell}w_\ell B_r(d_\ell),\qquad\text{(S33)}
$$

$$
\mathrm{YLL}_s(H)=\sum_{m=0}^{12H-1}(1+r)^{-t_m}\sum_a q_{sma}B_r(L_a).\qquad\text{(S34)}
$$

## Choice of program and per-dose price ceiling

$\Delta H_s$ is health loss averted and $\Delta C_s$ incremental cost relative to current provision. The valuation $\lambda$ is expressed per health-year averted. $\mathrm{NHB}$, $\mathrm{EOL}$ and $\mathrm{NMB}$ denote net health benefit, expected opportunity loss and net monetary benefit, respectively. $H_s$, $C_s$ and discounted actual intranasal doses $N_s^{\mathrm{disc}}$ determine value at delivered price $p$. The price boundary compares each intranasal strategy against the best standard program in $\mathcal S$. In S39 the differences refer to that comparator. $\Delta T_s$, $\Delta V_s$ and $\Delta A_s$ are incremental treatment, standard vaccine and administration costs.

$$
E[\mathrm{NHB}_s(\lambda)]=E[\Delta H_s]-\frac{E[\Delta C_s]}{\lambda},\qquad\text{(S35)}
$$

$$
\mathrm{EOL}_s(\lambda)=E\left[\max_j \mathrm{NHB}_j(\lambda)-\mathrm{NHB}_s(\lambda)\right],\qquad\text{(S36)}
$$

$$
E[\mathrm{NMB}_s(p,\lambda)]=E[\lambda H_s-C_s-pN_s^{\mathrm{disc}}].\qquad\text{(S37)}
$$

$$
p_s^*(\lambda)=\frac{E[\lambda H_s-C_s]-\max_{j\in\mathcal S}E[\lambda H_j-C_j]}{N_s^{\mathrm{disc}}}.\qquad\text{(S38)}
$$

$$
p_s^*=\frac{\lambda E[\Delta H_s]}{N_s^{\mathrm{disc}}}
-\frac{E[\Delta T_s]}{N_s^{\mathrm{disc}}}-\frac{E[\Delta V_s]}{N_s^{\mathrm{disc}}}-\frac{E[\Delta A_s]}{N_s^{\mathrm{disc}}}.\qquad\text{(S39)}
$$

## Parameter uncertainty and clinical sensitivities

$\mathrm{EVPI}$ measures the expected value of resolving the uncertainty represented by paired draws. For the mild-mortality sensitivity, $r_m$ is the mild-to-typical infant mortality risk ratio, $q_a(r_m)$ the recalibrated typical-course risk and $\Delta O_{\mathrm{typ},a}$, $\Delta O_{\mathrm{mild},a}$ the onset differences (comparator minus intervention).

$$
\mathrm{EVPI}=E\!\left[\max_s\mathrm{NMB}_s\right]-\max_s E[\mathrm{NMB}_s].\qquad\text{(S40)}
$$

$$
\Delta D(r_m)=\sum_a q_a(r_m)\left[\Delta O_{\mathrm{typ},a}+r_m\Delta O_{\mathrm{mild},a}\right],\qquad\text{(S41)}
$$

## Predictive checks

$y_i$ and $\hat y_i$ are observed and predicted totals in the same surveillance intervals. WAPE is weighted absolute percentage error and $Q$ compares cumulative predicted and observed cases.

$$
WAPE=100\times\frac{\sum_i|\hat y_i-y_i|}{\sum_i y_i}.\qquad\text{(S42)}
$$

$$
Q=\frac{\sum_i\hat y_i}{\sum_i y_i}.\qquad\text{(S43)}
$$

## Supplementary Table S8 state transitions and layer-weighted force of infection

In Table S8, susceptible state $X$ enters typical or mild latent and infectious courses, natural immunity wanes through $R$ and $W$ (with boosting rate $\kappa\lambda$) to $S_w$, acellular/whole-cell primary ($P_{a1,2}, P_{w1,2}$) and adolescent Tdap ($T_{a1,2}, T_{w1,2}$) states wane through two stages, and maternal passive protection $M_j^{(1..4)}$ wanes over four stages of total mean duration 120 days within nasal layer $j$.

$$
\begin{array}{rcl}
X &\xrightarrow{\lambda\sigma_X\pi_X}& E_t\xrightarrow{1/L}I_t\xrightarrow{1/D_t}R\\
X &\xrightarrow{\lambda\sigma_X(1-\pi_X)}& E_m\xrightarrow{1/L}I_m\xrightarrow{1/D_m}R\\
R&\xrightarrow{2/D_R}&W\xrightarrow{2/D_R}S_w,\qquad W\xrightarrow{\kappa\lambda}R\\
P_{a1}&\xrightarrow{2/D_a}&P_{a2}\xrightarrow{2/D_a}S_a\\
P_{w1}&\xrightarrow{2/D_w}&P_{w2}\xrightarrow{2/D_w}S_w\\
T_{a1}&\xrightarrow{2/D_T}&T_{a2}\xrightarrow{2/D_T}S_a\\
T_{w1}&\xrightarrow{2/D_T}&T_{w2}\xrightarrow{2/D_T}S_w\\
M_j^{(1)}&\xrightarrow{4/120}&M_j^{(2)}\xrightarrow{4/120}M_j^{(3)}\xrightarrow{4/120}M_j^{(4)}\xrightarrow{4/120}U_j
\end{array}\qquad\text{(S44)}
$$

$$
J_h(t)=\frac{\sum_{a:g(a)=h}\sum_{j=0}^{2}v_j[I_{t,aj}(t)+\rho I_{m,aj}(t)]}{N_h(t)}.\qquad\text{(S45)}
$$

$$
\lambda_a(t)=q\,s(t)\,c_a\sum_h\{C^{home}_{g(a)h}(t)+m(t)C^{other}_{g(a)h}(t)\}J_h(t)+\iota(t),\qquad\text{(S46)}
$$

## Supplementary Table S10 observation likelihoods and composite objective

In Table S10, interval case counts follow the negative binomial mass function $f_{\mathrm{NB}}(y_i;\mu_i,k_i)$ and annual known-age counts follow the conditional Dirichlet–multinomial mass function $f_{\mathrm{DM}}(\mathbf n_y\mid N_y,\mathbf p_y,\kappa)$, combined with the optimization-scale prior penalty in $\mathcal L(z)$.

$$
f_{\mathrm{NB}}(y_i;\mu_i,k_i)=\frac{\Gamma(y_i+k_i)}{\Gamma(k_i)\Gamma(y_i+1)}
\left(\frac{k_i}{k_i+\mu_i}\right)^{k_i}
\left(\frac{\mu_i}{k_i+\mu_i}\right)^{y_i}.\qquad\text{(S47)}
$$

$$
f_{\mathrm{DM}}(\mathbf n_y\mid N_y,\mathbf p_y,\kappa)
=\frac{\Gamma(N_y+1)\Gamma(\kappa)}{\Gamma(N_y+\kappa)}
\prod_g\frac{\Gamma(n_{yg}+\kappa p_{yg})}{\Gamma(n_{yg}+1)\Gamma(\kappa p_{yg})}.\qquad\text{(S48)}
$$

$$
\mathcal L(z)=-\sum_{i\in\mathcal I_{\mathrm{fit}}}\log f_{\mathrm{NB}}(y_i;\mu_i(z),k_i(z))
-\sum_{y\in\mathcal Y_{\mathrm{fit}}}\log f_{\mathrm{DM}}(\mathbf n_y\mid N_y,\mathbf p_y(z),\kappa(z))
-\log p_z(z).\qquad\text{(S49)}
$$

## Supplementary Table S20 horizon-specific matching target

In Table S20, $\tau_H$ denotes the common adolescent reported-case target over evaluation horizon $H$ when both full-strength mechanisms produce positive adolescent reductions.

$$
\tau_H=\tfrac12\min\{G_A(1;H),G_O(1;H)\},\qquad G_A(1;H)>0,\ G_O(1;H)>0.\qquad\text{(S50)}
$$
