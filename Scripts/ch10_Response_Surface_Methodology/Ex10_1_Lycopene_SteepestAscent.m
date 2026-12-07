% Ex10_1_Lycopene_SteepestAscent.m
% Lesson 10 - Response Surface Methodology, Example 10.1
% First-order model and method of steepest ascent:
% extraction of lycopene from tomato peels (ethyl acetate, batch extractor).
%
% Factors (natural units X -> coded x = (X - X0)/dX):
%   x1 = extraction temperature T   30 / 35 / 40 degC   (X0 = 35, dX = 5)
%   x2 = extraction time t          20 / 30 / 40 min    (X0 = 30, dX = 10)
% Response: lycopene recovery y [%] (referred to exhaustive extraction)
%
% Design: 2^2 factorial + 5 center points (9 runs).
% Notation as in the slides: y = X p + e, p_hat = (X'X)^-1 X'y.
% Pseudo-experimental data (known truth + noise), typed in so that the
% script is self-contained. The Python version gives identical numbers;
% any other environment would do as well.

clear; clc; close all

%% 1. Design (standard order) and data
T0 = 35; dT = 5;            % degC
t0 = 30; dt = 10;           % min
xF = [-1 -1; 1 -1; -1 1; 1 1];          % factorial runs
yF = [63.8; 70.2; 69.1; 76.3];          % recovery [%]
yC = [70.3; 70.9; 69.3; 70.5; 70.1];    % 5 center points
nF = numel(yF); nC = numel(yC);

%% 2. First-order model y = p0 + p1 x1 + p2 x2, fitted on all 9 runs
x = [xF; zeros(nC, 2)];
y = [yF; yC];
X = [ones(nF + nC, 1), x];
p_hat = (X' * X) \ (X' * y);
fprintf('First-order model (coded): y_hat = %.3f %+.3f x1 %+.3f x2\n', p_hat);

%% 3. ANOVA: is the first-order model adequate?
% pure error from the center points; interaction and curvature tested
% against pure error (single-degree-of-freedom contrasts, as in Lesson 9)
SS_PE = sum((yC - mean(yC)).^2); df_PE = nC - 1; MS_PE = SS_PE / df_PE;
SS_reg = nF * (p_hat(2)^2 + p_hat(3)^2);           % orthogonal design
p12 = sum(xF(:,1) .* xF(:,2) .* yF) / nF;          % interaction coefficient
SS_int = nF * p12^2;
SS_curv = nF * nC * (mean(yF) - mean(yC))^2 / (nF + nC);
SS_T = sum((y - mean(y)).^2);

fprintf('\nSource        SS        df    MS        F        p-value\n');
names = {'Regression', 'Interaction', 'Curvature'};
SSs = [SS_reg, SS_int, SS_curv]; dfs = [2, 1, 1];
for j = 1:3
    F = (SSs(j) / dfs(j)) / MS_PE;
    fprintf('%-12s %8.4f  %3d  %8.4f  %7.2f  %8.4f\n', names{j}, SSs(j), dfs(j), ...
            SSs(j)/dfs(j), F, 1 - fcdf(F, dfs(j), df_PE));
end
fprintf('%-12s %8.4f  %3d  %8.4f\n', 'Pure error', SS_PE, df_PE, MS_PE);
fprintf('%-12s %8.4f  %3d   (sum of parts = %.4f)\n', 'Total', SS_T, nF+nC-1, ...
        SS_reg + SS_int + SS_curv + SS_PE);
fprintf('interaction coefficient p12 = %.3f;  ybarF - ybarC = %.3f\n', p12, mean(yF) - mean(yC));
fprintf('SE(p_j) = %.3f  (pure error, %d df)\n', sqrt(MS_PE / nF), df_PE);

%% 4. Path of steepest ascent: x_j proportional to p_j
% base step: 1 coded unit of x1 (5 degC); x2 step = p2/p1 coded units
dx1 = 1;
dx2 = p_hat(3) / p_hat(2) * dx1;
fprintf('\nstep: dx1 = %.3f (%.1f degC), dx2 = %.3f (%.2f min)\n', dx1, dx1*dT, dx2, dx2*dt);
dt_step = round(dx2 * dt);             % rounded to a practical value: 8 min
fprintf('time step rounded to %d min (coded %.2f)\n', dt_step, dt_step/dt);

% runs actually made along the path (k = step number)
k = (1:8)';
T_path = T0 + k * dx1 * dT;
t_path = t0 + k * dt_step;
y_path = [74.3; 79.1; 81.8; 84.1; 85.0; 86.3; 84.4; 82.6];
fprintf('\n k   x1     x2     T [degC]  t [min]   y_obs [%%]   y_hat(plane)\n');
for i = 1:numel(k)
    x1 = (T_path(i) - T0) / dT; x2 = (t_path(i) - t0) / dt;
    fprintf('%2d  %5.2f  %5.2f   %6.1f   %6.1f    %6.1f     %6.1f\n', k(i), x1, x2, ...
            T_path(i), t_path(i), y_path(i), [1 x1 x2] * p_hat);
end
[ybest, kb] = max(y_path);
fprintf('best point on the path: k = %d, T = %.0f degC, t = %.0f min, y = %.1f %%\n', ...
        k(kb), T_path(kb), t_path(kb), ybest);
fprintf('two consecutive decreases after it -> stop; next: new design centered there\n');

%% 5. Known-truth check (only possible with pseudo-experimental data)
y_true = @(T, t) 86 - 0.012*(T - 60).^2 - 0.0024*(t - 80).^2 - 0.002*(T - 60).*(t - 80);
fprintf('\ntrue optimum: T = 60 degC, t = 80 min, y = %.1f %%;  true y at the best path point = %.1f %%\n', ...
        y_true(60, 80), y_true(T_path(kb), t_path(kb)));

%% 6. Figure: response along the path
kk = [0; k];
figure
plot(kk, [mean(yC); y_path], 'o-', 'LineWidth', 1.5); hold on
plot(kk, p_hat(1) + p_hat(2)*kk*dx1 + p_hat(3)*kk*dt_step/dt, '--', 'LineWidth', 1.5)
xlabel('step k along the path'); ylabel('lycopene recovery y [%]')
legend('observed', 'first-order prediction', 'Location', 'northwest'); grid on
