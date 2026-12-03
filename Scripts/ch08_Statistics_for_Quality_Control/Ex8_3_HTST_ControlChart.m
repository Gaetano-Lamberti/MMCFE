% Example 8.3 - Outlet temperature of the holding tube of an HTST milk pasteurizer:
% control charts with autocorrelated data.
%
% Lesson 8 "Statistics for quality control", Section 8.8.
% The temperature at the end of the holding tube is a critical control point (HACCP): legal
% minimum 71.7 C for 15 s. The set-point is 72.3 C; the logger records one value every 10 s.
%   Phase I  (0-30 min, 180 points): the process is in control -> estimate the limits.
%   Phase II (30-60 min, 180 points): at t = 50 min the hot-water temperature drops and the
%            mean outlet temperature falls by 0.25 C.
%
% Pseudo-data:  T_k = mu + d_k + e_k
%   d_k = phi d_(k-1) + a_k   process disturbance, AR(1), phi = 0.9, sd(a) = 0.05 C
%   e_k                        measurement noise, white, sd = 0.02 C
% Steps: 1) naive I-MR chart; 2) autocorrelation function; 3) effective sample size;
%        4) AR(1) model and chart of the residuals; 5) Phase II.
% Random numbers from the portable generator (same numbers as the Python version).
% Base MATLAB only: no toolbox needed.

clear; clc; close all

% ------------------------------------------------------------------ pseudo-data
Ts = 10;                         % sampling time [s]
N = 360;  N1 = 180;              % total points, Phase I points
mu = 72.30;  phi = 0.90;  sa = 0.05;  se = 0.02;
k_shift = 301;  delta = -0.25;   % shift at t = 50 min (MATLAB index 301 = reading 300 from 0)
TL = 71.7;                       % legal minimum [C]
seed = 19620504;

[z, st] = prng_normal(N + 100, seed);       % 100 extra values: burn-in of the AR(1) process
d = zeros(N + 100, 1);
for k = 2:N + 100
    d(k) = phi*d(k - 1) + sa*z(k);
end
d = d(101:end);
[e, st] = prng_normal(N, st);
T = round((mu + d + se*e + delta*((1:N)' >= k_shift))*100)/100;   % logger resolution 0.01 C
t_min = (0:N-1)'*Ts/60;

x1 = T(1:N1);                                % Phase I
fprintf('Example 8.3 - HTST pasteurizer, holding-tube outlet temperature\n');
fprintf('\nPhase I: %d readings, mean = %.3f C, s = %.4f C\n', N1, mean(x1), std(x1));

% ------------------------------------------------------------------ 1) naive I-MR chart
MR = abs(diff(x1));  MRbar = mean(MR);
sig_MR = MRbar/1.128;                        % d2 = 1.128 for moving ranges of 2
CL = mean(x1);  UCL = CL + 3*sig_MR;  LCL = CL - 3*sig_MR;
out1 = sum(x1 > UCL | x1 < LCL);
fprintf('\n1) Naive individuals chart\n');
fprintf('  MRbar = %.4f C -> sigma_hat = MRbar/1.128 = %.4f C   (sample s = %.4f C)\n', MRbar, sig_MR, std(x1));
fprintf('  limits: %.3f - %.3f C;  Phase I points outside: %d of %d (%.0f %%)\n', LCL, UCL, out1, N1, 100*out1/N1);
fprintf('  expected for an in-control process with independent data: 0.27 %% (about 0.5 points)\n');

% ------------------------------------------------------------------ 2) autocorrelation
r = acf(x1, 20);
lags = [1 2 3 5 10 20];
fprintf('\n2) Autocorrelation (Phase I)\n');
fprintf('  lag:  '); fprintf('  %5d', lags); fprintf('\n');
fprintf('  r_h:  '); fprintf('  %5.2f', r(lags)); fprintf('\n');
fprintf('  95%% band for white noise: +/- 2/sqrt(n) = +/- %.3f\n', 2/sqrt(N1));

% ------------------------------------------------------------------ 3) effective sample size
r1 = r(1);
n_eff = N1*(1 - r1)/(1 + r1);
fprintf('\n3) Effective sample size for the mean (AR(1) approximation)\n');
fprintf('  n_eff = n (1 - r1)/(1 + r1) = %d (1 - %.3f)/(1 + %.3f) = %.1f\n', N1, r1, r1, n_eff);
half_naive = t_ppf(0.975, N1 - 1)*std(x1)/sqrt(N1);
half_eff = t_ppf(0.975, n_eff - 1)*std(x1)/sqrt(n_eff);
fprintf('  95%% CI half-width on the mean: naive %.4f C, corrected %.4f C (x%.1f)\n', half_naive, half_eff, half_eff/half_naive);
fprintf('  t quantiles: t(%d; 0.975) = %.3f, t(%.1f; 0.975) = %.3f\n', N1 - 1, t_ppf(0.975, N1 - 1), n_eff - 1, t_ppf(0.975, n_eff - 1));

% ------------------------------------------------------------------ 4) AR(1) model, residual chart
xc = x1 - mean(x1);
phi_hat = sum(xc(2:end).*xc(1:end-1))/sum(xc(1:end-1).^2);   % least squares, through the origin
res1 = xc(2:end) - phi_hat*xc(1:end-1);
sa_hat = sqrt(sum(res1.^2)/(numel(res1) - 1));
r_res = acf(res1, 5);
out_r1 = sum(abs(res1) > 3*sa_hat);
fprintf('\n4) AR(1) model  x_k - mu = phi (x_(k-1) - mu) + a_k\n');
fprintf('  phi_hat = %.3f   sigma_a_hat = %.4f C   (process sd = sigma_a/sqrt(1-phi^2) = %.4f C)\n', ...
        phi_hat, sa_hat, sa_hat/sqrt(1 - phi_hat^2));
fprintf('  residual autocorrelation r1..r3 = %+.2f %+.2f %+.2f\n', r_res(1:3));
fprintf('  residual chart limits: +/- 3 sigma_a = +/- %.3f C; Phase I residuals outside: %d of %d\n', ...
        3*sa_hat, out_r1, numel(res1));

% ------------------------------------------------------------------ 5) Phase II
xc_all = T - mean(x1);
res = [NaN; xc_all(2:end) - phi_hat*xc_all(1:end-1)];
i2 = (N1+1:N)';
naive_out = i2(T(i2) > UCL | T(i2) < LCL);
res_out = i2(abs(res(i2)) > 3*sa_hat);
first_after = naive_out(find(naive_out >= k_shift, 1));
fprintf('\n5) Phase II (shift of -0.25 C at t = 50.0 min, reading 300)\n');
fprintf('  naive chart: %d points outside; before the shift: %d (false alarms); first after the shift at t = %.2f min\n', ...
        numel(naive_out), sum(naive_out < k_shift), t_min(first_after));
fprintf('  residual chart: alarms at t = %s min\n', strjoin(compose('%.2f', t_min(res_out)), ', '));
fprintf('  mean after the shift = %.3f C; Cpl before = %.2f, after = %.2f\n', mean(T(k_shift:end)), ...
        (mean(x1) - TL)/(3*std(x1)), (mean(T(k_shift:end)) - TL)/(3*std(x1)));

% ------------------------------------------------------------------ figures
figure('Position', [100 100 900 330]); hold on
plot(t_min, T, '.-');
yline(UCL, '--'); yline(CL, '-'); yline(LCL, '--');
al = T > UCL | T < LCL;  plot(t_min(al), T(al), 'o');
xline(30, ':', 'Phase I | Phase II'); xline(50, ':', 'shift');
xlabel('time t [min]'); ylabel('T [°C]'); xlim([0 60]); box off

figure; hold on
h = 1:20;  rr = acf(res1, 20);
bar(h, [r(:) rr(:)]);
yline(2/sqrt(N1), ':'); yline(-2/sqrt(N1), ':');
xlabel('lag h'); ylabel('r_h'); legend('data T_k', 'AR(1) residuals'); box off

figure('Position', [100 100 900 330]); hold on
plot(t_min, res, '.-');
yline(3*sa_hat, '--'); yline(0, '-'); yline(-3*sa_hat, '--');
am = abs(res) > 3*sa_hat;  plot(t_min(am), res(am), 'o');
xline(30, ':'); xline(50, ':');
xlabel('time t [min]'); ylabel('residual a_k [°C]'); xlim([0 60]); box off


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

function r = acf(x, maxlag)
% Sample autocorrelation function r_1 ... r_maxlag.
x = x(:) - mean(x);  c0 = sum(x.*x);
r = zeros(maxlag, 1);
for h = 1:maxlag
    r(h) = sum(x(h+1:end).*x(1:end-h))/c0;
end
end

function t = t_ppf(p, nu)
% Quantile of Student's t (p > 0.5); nu may be non-integer.
u = betaincinv(2*(1 - p), nu/2, 0.5);
t = sqrt(nu*(1/u - 1));
end
