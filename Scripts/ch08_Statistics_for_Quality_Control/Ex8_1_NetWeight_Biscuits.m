% Example 6.1 - Net weight of 500 g biscuit packs: descriptive statistics, tests and capability.
%
% Lesson 8 "Statistics for quality control", Section 6.8 (Q1, Sections 6.4 and 6.6.5).
% A batch of 3000 packs (one hour of the packing line) is checked with the reference test of the
% EU "e-mark" directive 76/211/EEC (Annex II), non-destructive testing:
%   - nominal quantity Qn = 500 g; tolerable negative error TNE = 15 g;
%   - T1 = Qn - TNE = 485 g (defective pack), T2 = Qn - 2 TNE = 470 g (no pack allowed below);
%   - mean criterion (batch > 500, sample of 50): xbar >= Qn - t(49; 0.995) s/sqrt(50) = Qn - 0.379 s;
%   - defectives, double sampling plan, batch 501-3200 (consolidated text), Eq. (14a):
%       first sample of 50: accept if d1 <= 2, reject if d1 >= 5, otherwise a second sample of 50;
%       accept if d1 + d2 <= 6, reject if >= 7. The plans are designed around p0 = 2.5 % (AQL):
%       the 2.5 % is not written in the directive, it is the acceptable quality level of the plans;
%   - no pack below T2.
% Then: confidence intervals on mu (t) and sigma (chi-square), capability index Cpl with its
% interval (Bissell, Eq. of 6.6.5), legal vs industrial capability, OC curve of the double plan.
%
% Pseudo-data: normal with mu = 501.5 g, sigma = 6.0 g, scale resolution 0.1 g.
% Random numbers from a portable generator (Park-Miller + Box-Muller): the Python version
% reads the same 50 weights and prints the same numbers.
% Base MATLAB only (betainc, betaincinv, gammaincinv, erfc): no toolbox needed.

clear; clc; close all

% ------------------------------------------------------------------ settings
Qn = 500;  TNE = 15;
T1 = Qn - TNE;  T2 = Qn - 2*TNE;
n = 50;
mu_true = 501.5;  sigma_true = 6.0;
seed = 20261104;

[z, ~] = prng_normal(n, seed);
w = round((mu_true + sigma_true*z)*10)/10;          % net weights [g], 0.1 g resolution

% ------------------------------------------------------------------ 1) descriptive statistics
xbar = mean(w);  s = std(w);  med = median(w);
g1 = mean((w - xbar).^3) / mean((w - xbar).^2)^1.5;      % sample skewness
g2 = mean((w - xbar).^4) / mean((w - xbar).^2)^2 - 3;    % sample excess kurtosis
fprintf('Example 6.1 - net weight of 500 g biscuit packs (n = 50)\n');
fprintf('\n1) Descriptive statistics\n');
fprintf('  mean = %.2f g   median = %.2f g   s = %.2f g   CoV = %.2f %%\n', xbar, med, s, 100*s/xbar);
fprintf('  min = %.1f g   max = %.1f g\n', min(w), max(w));
fprintf('  skewness g1 = %+.3f (SE ~ %.3f)   excess kurtosis g2 = %+.3f (SE ~ %.3f)\n', ...
        g1, sqrt(6/n), g2, sqrt(24/n));
fprintf('  -> both within 2 SE of zero: no evidence against normality\n');

% ------------------------------------------------------------------ 2) mean criterion = one-sided t test
nu = n - 1;
t995 = t_ppf(0.995, nu);
k_mean = t995/sqrt(n);
lim = Qn - k_mean*s;
t_stat = (xbar - Qn)/(s/sqrt(n));
p_low = t_cdf(t_stat, nu);                          % H1: mu < Qn
fprintf('\n2) Mean criterion (H0: mu >= Qn, H1: mu < Qn, alpha = 0.005)\n');
fprintf('  t(49; 0.995) = %.3f  ->  factor t/sqrt(n) = %.3f\n', t995, k_mean);
if xbar >= lim, verdict = 'ACCEPT'; else, verdict = 'REJECT'; end
fprintf('  limit Qn - %.3f s = %.2f g;  xbar = %.2f g -> %s\n', k_mean, lim, xbar, verdict);
fprintf('  t statistic = %+.3f, one-sided p-value = %.3f\n', t_stat, p_low);

% ------------------------------------------------------------------ 3) defectives (attributes)
d1 = sum(w < T1);  d2 = sum(w < T2);
if d1 <= 2, v1 = 'ACCEPT'; elseif d1 >= 5, v1 = 'REJECT'; else, v1 = 'SECOND SAMPLE'; end
fprintf('\n3) Defectives\n');
fprintf('  packs below T1 = %.0f g: %d  (first sample: accept if <= 2, reject if >= 5, otherwise 50 more and accept if d1 + d2 <= 6) -> %s\n', T1, d1, v1);
fprintf('  packs below T2 = %.0f g: %d  (must be 0)\n', T2, d2);
fprintf('  packs below Qn = %.0f g: %d of %d (legal, as long as the mean is right)\n', Qn, sum(w < Qn), n);

% ------------------------------------------------------------------ 4) confidence intervals
t975 = t_ppf(0.975, nu);
ci_mu = xbar + [-1 1]*t975*s/sqrt(n);
c_lo = chi2_ppf(0.025, nu);  c_hi = chi2_ppf(0.975, nu);
ci_s = [s*sqrt(nu/c_hi), s*sqrt(nu/c_lo)];
fprintf('\n4) 95%% confidence intervals\n');
fprintf('  mu:    [%.2f, %.2f] g   (t(49; 0.975) = %.3f)\n', ci_mu, t975);
fprintf('  sigma: [%.2f, %.2f] g   (chi2(49; 0.025) = %.2f, chi2(49; 0.975) = %.2f)\n', ci_s, c_lo, c_hi);

% ------------------------------------------------------------------ 5) capability
Cpl = (xbar - T1)/(3*s);
p_T1 = norm_cdf((T1 - xbar)/s);
se_Cpl = sqrt(1/(9*n) + Cpl^2/(2*(n - 1)));          % Bissell (1990), 6.6.5
z975 = 1.959964;
ci_Cpl = Cpl + [-1 1]*z975*se_Cpl;
Cpl_law = z975/3;                                     % 2.5 % below T1  <=>  Cpl = z(0.975)/3
fprintf('\n5) Capability with respect to T1 (one-sided, lower limit)\n');
fprintf('  Cpl = (xbar - T1)/(3 s) = %.2f\n', Cpl);
fprintf('  SE(Cpl) = sqrt(1/(9n) + Cpl^2/(2(n-1))) = %.3f;  95%% interval: %.2f to %.2f\n', se_Cpl, ci_Cpl);
fprintf('    (the bounds of sigma alone would give %.2f to %.2f: too narrow, it ignores the uncertainty of xbar)\n', ...
        (xbar - T1)/(3*ci_s(2)), (xbar - T1)/(3*ci_s(1)));
fprintf('  expected fraction below T1 = Phi((T1 - xbar)/s) = %.2f %%  (%.0f ppm)\n', 100*p_T1, 1e6*p_T1);
if Cpl >= Cpl_law, txt = 'met'; else, txt = 'not met'; end
if ci_Cpl(1) < Cpl_law, txt = [txt ', but the interval of Cpl reaches below it: thin margin']; end
fprintf('  law (AQL 2.5 %% below T1)  <=>  Cpl >= z(0.975)/3 = %.2f: %s\n', Cpl_law, txt);
if Cpl >= 1.33, txt = 'met'; else, txt = 'not met'; end
fprintf('  industrial target Cpl >= 1.33 (about 32 ppm): %s\n', txt);
mu_133 = T1 + 3*1.33*s;
fprintf('  to reach Cpl = 1.33 with this s: mean %.1f g (give-away %.1f g/pack, %.1f %%)\n', ...
        mu_133, mu_133 - Qn, 100*(mu_133 - Qn)/Qn);
fprintf('  or keep the mean and reduce s to %.2f g\n', (xbar - T1)/(3*1.33));

% ------------------------------------------------------------------ 6) OC curve of the e-mark double plan, Eq. (14a)
p0 = 0.025;  p1 = 0.10;
fprintf('\n6) OC curve: probability of accepting the batch\n');
fprintf('      p     first sample only (14)   double plan (14a)\n');
for p = [0.005 0.01 0.025 0.05 0.10]
    fprintf('  %6.3f        %.3f                 %.3f\n', p, binom_cdf(2, n, p), Pa_double(p));
end
fprintf('  producer''s risk alpha = 1 - Pa(p0 = 2.5 %%): first sample %.3f, double plan %.3f\n', 1 - binom_cdf(2, n, p0), 1 - Pa_double(p0));
fprintf('  consumer''s risk beta  = Pa(p1 = 10 %%):      first sample %.3f, double plan %.3f\n', binom_cdf(2, n, p1), Pa_double(p1));
fprintf('  this process (p = %.4f): Pa = %.4f (first sample), %.4f (double plan)\n', p_T1, binom_cdf(2, n, p_T1), Pa_double(p_T1));

% ------------------------------------------------------------------ figure: histogram + normal probability plot
figure('Position', [100 100 900 380]);
subplot(1, 2, 1); hold on
histogram(w, 482:3:518, 'FaceColor', [0.71 0.76 0.90], 'EdgeColor', [0.14 0.25 0.60]);
xx = linspace(480, 522, 300);
plot(xx, n*3*exp(-0.5*((xx - xbar)/s).^2)/(s*sqrt(2*pi)), 'Color', [0.14 0.25 0.60], 'LineWidth', 2);
xline(T1, '--', 'T_1'); xline(Qn, '--', 'Q_n'); xline(xbar, '--', 'mean');
xlabel('net weight x [g]'); ylabel('count'); box off
subplot(1, 2, 2); hold on
ws = sort(w);  pp = ((1:n)' - 0.5)/n;                        % plotting positions (i - 0.5)/n
zq = sqrt(2)*erfinv(2*pp - 1);
plot(zq, ws, 'o', 'Color', [0.14 0.25 0.60]);
plot([-2.6 2.6], xbar + [-2.6 2.6]*s, 'Color', [0.83 0.33 0], 'LineWidth', 1.5);
xlabel('standard normal quantile z'); ylabel('ordered weight x_{(i)} [g]');
title('normal probability plot'); box off

% OC curves (Section 6.4.2)
figure; hold on
pg = linspace(1e-6, 0.16, 301);
plot(100*pg, arrayfun(@Pa_double, pg), 'LineWidth', 2, 'DisplayName', 'e-mark double plan (n = 50+50)');
plot(100*pg, arrayfun(@(p) binom_cdf(2, 50, p), pg), '--', 'LineWidth', 1.8, 'DisplayName', 'first sample only (n = 50, c = 2)');
plot(100*pg, arrayfun(@(p) binom_cdf(7, 125, p), pg), '-.', 'LineWidth', 1.8, 'DisplayName', 'single plan n = 125, c = 7');
xline(100*p0, ':', 'p_0'); xline(100*p1, ':', 'p_1');
xlabel('fraction defective in the batch p [%]'); ylabel('P_a = P(accept)'); legend; box off


% ================================================================== local functions
function [z, state] = prng_normal(n, state)
% Portable standard normal generator (Park-Miller minimal standard + Box-Muller).
z = zeros(n, 1);
for i = 1:n
    state = mod(16807*state, 2147483647);  u1 = state/2147483647;
    state = mod(16807*state, 2147483647);  u2 = state/2147483647;
    z(i) = sqrt(-2*log(u1))*cos(2*pi*u2);
end
end

function P = norm_cdf(z)
% Standard normal CDF.
P = 0.5*erfc(-z/sqrt(2));
end

function P = t_cdf(t, nu)
% Student's t CDF via the regularized incomplete beta function.
tail = 0.5*betainc(nu/(nu + t^2), nu/2, 0.5);
if t < 0, P = tail; else, P = 1 - tail; end
end

function t = t_ppf(p, nu)
% Quantile of Student's t (p > 0.5).
u = betaincinv(2*(1 - p), nu/2, 0.5);
t = sqrt(nu*(1/u - 1));
end

function x = chi2_ppf(p, nu)
% Quantile of the chi-square distribution.
x = 2*gammaincinv(p, nu/2);
end

function P = binom_pmf(d, n, p)
% P(D = d) for D ~ B(n, p).
P = nchoosek(n, d)*p^d*(1 - p)^(n - d);
end

function P = binom_cdf(c, n, p)
% P(D <= c) for D ~ B(n, p).
P = 0;
for d = 0:c
    P = P + binom_pmf(d, n, p);
end
end

function P = Pa_double(p)
% P(accept) of the e-mark double plan, Eq. (14a): n1 = n2 = 50, Ac1 = 2, Re1 = 5, Ac2 = 6 (cumulative).
P = binom_cdf(2, 50, p) + binom_pmf(3, 50, p)*binom_cdf(3, 50, p) + binom_pmf(4, 50, p)*binom_cdf(2, 50, p);
end
