% Example 8.2 - Final moisture of biscuits baked in three ovens: one-way ANOVA and ANCOVA.
%
% Lesson 8 "Statistics for quality control", Section 8.8.
% Response y: final moisture of the biscuit [% w.b.]; covariate x: moisture of the dough
% batch [% w.b.]; factor: oven (A, B, C), six batches per oven.
%
% Question: do the three ovens give the same final moisture?
%  1) one-way ANOVA on y only (Section 8.5);
%  2) ANCOVA: the same comparison after removing the linear effect of x (common slope).
%
% Base MATLAB only (betainc, betaincinv): anova1 / aoctool of the Statistics Toolbox give the
% same tables, but are not needed. The Python version prints the same numbers.

clear; clc; close all

% ------------------------------------------------------------------ data (rows = ovens A, B, C)
x = [21.1 23.0 22.8 20.2 20.6 20.2;      % dough moisture [% w.b.]
     21.9 20.9 22.1 18.2 23.3 20.9;
     22.0 20.8 20.4 21.7 22.2 20.7];
y = [3.10 3.73 3.55 2.72 2.99 2.79;      % final moisture [% w.b.]
     3.32 3.10 3.49 2.26 3.77 3.17;
     3.72 3.27 3.11 3.59 3.77 3.24];
ovens = 'ABC';
[k, n] = size(y);                        % k groups (treatments), n replicates per group
N = k*n;
alpha = 0.05;

% ------------------------------------------------------------------ 1) one-way ANOVA
ybar_i = mean(y, 2);                     % treatment means (column vector)
ybar = mean(y(:));                       % grand mean
SS_T = sum((y(:) - ybar).^2);            % total
SS_A = n*sum((ybar_i - ybar).^2);        % between ovens (treatments)
SS_E = sum(sum((y - ybar_i).^2));        % within ovens (error)
df_A = k - 1;  df_E = N - k;
MS_A = SS_A/df_A;  MS_E = SS_E/df_E;
F_A = MS_A/MS_E;
p_A = 1 - f_cdf(F_A, df_A, df_E);
Fcrit = f_ppf(1 - alpha, df_A, df_E);

fprintf('Example 8.2 - three ovens, final moisture of biscuits\n');
fprintf('\nGroup means\n  oven   mean x [%%]   mean y [%%]   s_y [%%]\n');
for i = 1:k
    fprintf('   %c      %7.3f      %7.3f     %6.3f\n', ovens(i), mean(x(i, :)), ybar_i(i), std(y(i, :)));
end
fprintf('  all     %7.3f      %7.3f\n', mean(x(:)), ybar);

fprintf('\n1) One-way ANOVA on y\n');
fprintf('  source       SS        df     MS        F       p\n');
fprintf('  ovens     %8.4f   %3d  %8.4f  %6.3f  %6.4f\n', SS_A, df_A, MS_A, F_A, p_A);
fprintf('  error     %8.4f   %3d  %8.4f\n', SS_E, df_E, MS_E);
fprintf('  total     %8.4f   %3d\n', SS_T, N - 1);
fprintf('  F critical (alpha = %.2f): F(%d,%d; 0.95) = %.3f\n', alpha, df_A, df_E, Fcrit);
if F_A > Fcrit
    fprintf('  -> reject H0: ovens differ\n');
else
    fprintf('  -> H0 not rejected: no evidence that the ovens differ\n');
end

% ------------------------------------------------------------------ 2) ANCOVA (common slope)
xbar_i = mean(x, 2);  xbar = mean(x(:));
Txx = sum((x(:) - xbar).^2);  Txy = sum((x(:) - xbar).*(y(:) - ybar));  Tyy = SS_T;
Exx = sum(sum((x - xbar_i).^2));
Exy = sum(sum((x - xbar_i).*(y - ybar_i)));
Eyy = SS_E;
beta = Exy/Exx;                          % common within-group slope
SSE_adj = Eyy - Exy^2/Exx;  dfE_adj = N - k - 1;
SST_adj = Tyy - Txy^2/Txx;               % total, adjusted for x
SSA_adj = SST_adj - SSE_adj;  dfA_adj = k - 1;
SSb = Exy^2/Exx;                         % due to the covariate (slope)
MSE_adj = SSE_adj/dfE_adj;
F_adj = (SSA_adj/dfA_adj)/MSE_adj;
p_adj = 1 - f_cdf(F_adj, dfA_adj, dfE_adj);
F_b = SSb/MSE_adj;
p_b = 1 - f_cdf(F_b, 1, dfE_adj);
Fcrit_adj = f_ppf(1 - alpha, dfA_adj, dfE_adj);

fprintf('\n2) ANCOVA: y adjusted for the dough moisture x (common slope)\n');
fprintf('  Exx = %.4f   Exy = %.4f   Eyy = %.4f\n', Exx, Exy, Eyy);
fprintf('  Txx = %.4f   Txy = %.4f   Tyy = %.4f\n', Txx, Txy, Tyy);
fprintf('  slope beta = Exy/Exx = %.4f (%% final per %% dough)\n', beta);
fprintf('  source            SS        df     MS          F        p\n');
fprintf('  covariate x    %8.4f   %3d  %9.5f  %8.2f  %.2e\n', SSb, 1, SSb, F_b, p_b);
fprintf('  ovens (adj.)   %8.4f   %3d  %9.5f  %8.2f  %.2e\n', SSA_adj, dfA_adj, SSA_adj/dfA_adj, F_adj, p_adj);
fprintf('  error (adj.)   %8.4f   %3d  %9.5f\n', SSE_adj, dfE_adj, MSE_adj);
fprintf('  F critical: F(%d,%d; 0.95) = %.3f\n', dfA_adj, dfE_adj, Fcrit_adj);
if F_adj > Fcrit_adj, fprintf('  -> reject H0: ovens differ\n'); else, fprintf('  -> H0 not rejected\n'); end

% adjusted means and pairwise comparisons (Bonferroni, 3 comparisons)
yadj = ybar_i - beta*(xbar_i - xbar);
m = k*(k - 1)/2;
tB = t_ppf(1 - alpha/(2*m), dfE_adj);
fprintf('\n  Adjusted means  y_i,adj = ybar_i - beta (xbar_i - xbar)\n');
for i = 1:k, fprintf('   %c: %.3f %%\n', ovens(i), yadj(i)); end
fprintf('  Pairwise differences (Bonferroni, t(%d; %.4f) = %.3f)\n', dfE_adj, 1 - alpha/(2*m), tB);
for i = 1:k
    for j = i+1:k
        d = yadj(i) - yadj(j);
        se = sqrt(MSE_adj*(2/n + (xbar_i(i) - xbar_i(j))^2/Exx));
        if abs(d) > tB*se, v = 'different'; else, v = 'not different'; end
        fprintf('   %c-%c: %+.3f +/- %.3f  -> %s\n', ovens(i), ovens(j), d, tB*se, v);
    end
end

% check of the ANCOVA assumption: the same slope in all ovens
SSE_sep = 0;
for i = 1:k
    xi = x(i, :) - xbar_i(i);  yi = y(i, :) - ybar_i(i);
    SSE_sep = SSE_sep + sum(yi.^2) - sum(xi.*yi)^2/sum(xi.^2);
end
df_sep = N - 2*k;
F_sl = ((SSE_adj - SSE_sep)/(k - 1))/(SSE_sep/df_sep);
p_sl = 1 - f_cdf(F_sl, k - 1, df_sep);
if p_sl > alpha, v = 'common slope acceptable'; else, v = 'slopes differ: ANCOVA not applicable'; end
fprintf('\n  Equal slopes? F = %.2f, p = %.3f -> %s\n', F_sl, p_sl, v);
% ------------------------------------------------------------------ 3) information criteria (Section 8.4)
% k = number of estimated parameters, sigma included: ANOVA (mu, tau_B, tau_C, sigma) = 4,
% common slope (+ beta) = 5, separate slopes (+ 2 slopes) = 7.
names = {'ANOVA only', 'ANCOVA, common slope', 'ANCOVA, separate slopes'};
SSEm = [SS_E, SSE_adj, SSE_sep];  km = [4 5 7];
AIC  = N*log(SSEm/N) + 2*km;
AICc = AIC + 2*km.*(km + 1)./(N - km - 1);
BIC  = N*log(SSEm/N) + km*log(N);
fprintf('\n3) Information criteria (least squares form)\n');
fprintf('  model                       k     SSE       AIC      AICc      BIC\n');
for j = 1:3
    fprintf('  %-26s %2d  %8.4f  %8.2f  %8.2f  %8.2f\n', names{j}, km(j), SSEm(j), AIC(j), AICc(j), BIC(j));
end
C = [AIC; AICc; BIC]';                       % rows = models, columns = criteria
W = exp(-(C - min(C))/2);  W = W./sum(W);
fprintf('  Akaike weights            AIC     AICc     BIC\n');
for j = 1:3
    fprintf('  %-24s %6.3f  %6.3f  %6.3f\n', names{j}, W(j, :));
end
fprintf('  -> F test and AICc: common slope; AIC: separate slopes; BIC: a tie. All: the covariate is needed.\n');

fprintf('\n  Residual standard deviation: ANOVA %.3f %%, ANCOVA %.3f %%\n', sqrt(MS_E), sqrt(MSE_adj));

% ------------------------------------------------------------------ figure
col = [0.14 0.25 0.60; 0.83 0.33 0.00; 0.18 0.49 0.20];  mk = 'os^';
figure('Position', [100 100 900 390]);
subplot(1, 2, 1); hold on
for i = 1:k
    plot(i + linspace(-0.08, 0.08, n), y(i, :), mk(i), 'Color', col(i, :), 'LineWidth', 1.5);
    plot(i + [-0.25 0.25], ybar_i(i)*[1 1], 'Color', col(i, :), 'LineWidth', 2.5);
end
set(gca, 'XTick', 1:3, 'XTickLabel', {'oven A', 'oven B', 'oven C'}); xlim([0.4 3.6]); ylim([2.15 3.9])
ylabel('final moisture y [% w.b.]'); title('ANOVA: y only'); box off
subplot(1, 2, 2); hold on
xx = linspace(min(x(:)) - 0.3, max(x(:)) + 0.3, 50);
for i = 1:k
    plot(x(i, :), y(i, :), mk(i), 'Color', col(i, :), 'LineWidth', 1.5, 'DisplayName', ['oven ' ovens(i)]);
    plot(xx, ybar_i(i) + beta*(xx - xbar_i(i)), 'Color', col(i, :), 'LineWidth', 1.8, 'HandleVisibility', 'off');
end
ylim([2.15 3.9]); xlabel('dough moisture x [% w.b.]'); ylabel('final moisture y [% w.b.]');
title('ANCOVA: y versus x, common slope'); legend('Location', 'northwest'); box off


% ================================================================== local functions
function P = f_cdf(F, d1, d2)
% CDF of the F distribution via the regularized incomplete beta function.
P = betainc(d1*F/(d1*F + d2), d1/2, d2/2);
end

function F = f_ppf(p, d1, d2)
% Quantile of the F distribution.
u = betaincinv(p, d1/2, d2/2);
F = d2*u/(d1*(1 - u));
end

function t = t_ppf(p, nu)
% Quantile of Student's t (p > 0.5).
u = betaincinv(2*(1 - p), nu/2, 0.5);
t = sqrt(nu*(1/u - 1));
end
