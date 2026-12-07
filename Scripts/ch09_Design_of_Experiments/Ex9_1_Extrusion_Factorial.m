% Ex9_1_Extrusion_Factorial.m
% Lesson 9 - Design of Experiments, Example 9.1
% 2^3 full factorial with 4 center points: expansion of an extruded breakfast cereal.
%
% Factors (natural units -> coded x = (X - X0)/dX):
%   A = barrel temperature T_b   140 / 155 / 170 degC
%   B = feed moisture w           16 /  19 /  22 % w.b.
%   C = screw speed N            250 / 300 / 350 rpm
% Response: sectional expansion index SEI [-]
%
% Notation as in the slides: y = X p + e, p_hat = (X'X)^-1 X'y.
% The data are pseudo-experimental (known truth + noise); they are typed in
% here so that the script is self-contained. Same numbers as the Python version.
% Requires: Statistics and Machine Learning Toolbox only for fcdf/tinv
% (any other software that gives F and t quantiles works just as well).

clear; clc;

%% 1. Design (standard order: A changes fastest) and data
xF = [-1 -1 -1;  1 -1 -1; -1  1 -1;  1  1 -1; ...
      -1 -1  1;  1 -1  1; -1  1  1;  1  1  1];
yF = [3.19 4.13 2.50 2.67 3.61 4.48 2.88 3.18]';   % factorial runs
yC = [3.58 3.55 3.63 3.69]';                       % center points
nF = numel(yF);  nC = numel(yC);

% randomized run order actually used on the line (rows 1-8 factorial, 9-12 center)
run_order = [5 11 2 8 12 3 9 6 1 4 7 10]; %#ok<NASGU>

%% 2. Model matrix with all interactions: I, A, B, C, AB, AC, BC, ABC
A = xF(:,1); B = xF(:,2); C = xF(:,3);
names = {'I','A','B','C','AB','AC','BC','ABC'};
X = [ones(nF,1) A B C A.*B A.*C B.*C A.*B.*C];

disp('X''X (should be N*I):'); disp(X'*X);

% orthogonal design: p_hat = X'y / N (no matrix inversion needed)
p_hat   = X'*yF / nF;
effects = 2*p_hat;          % effect = ybar(+) - ybar(-) = 2 p_j
SS      = nF*p_hat.^2;      % sum of squares of each effect, 1 dof each

%% 3. Pure error from center points and curvature test
SS_PE = sum((yC - mean(yC)).^2);
df_PE = nC - 1;
MS_PE = SS_PE/df_PE;
ybarF = mean(yF);  ybarC = mean(yC);
SS_curv = nF*nC*(ybarF - ybarC)^2/(nF + nC);

fprintf('\nTerm   coeff p_j   effect     SS        F         p-value\n');
for j = 2:8
    F  = SS(j)/MS_PE;
    pv = 1 - fcdf(F, 1, df_PE);
    fprintf('%-5s %8.4f  %8.4f  %8.4f  %8.2f  %8.4f\n', names{j}, p_hat(j), effects(j), SS(j), F, pv);
end
Fc = SS_curv/MS_PE;
fprintf('curv   ybarF-ybarC = %7.4f   SS = %.4f  F = %.2f  p = %.4f\n', ...
        ybarF - ybarC, SS_curv, Fc, 1 - fcdf(Fc, 1, df_PE));
fprintf('pure error: SS = %.4f, df = %d, MS = %.5f, s = %.4f\n', SS_PE, df_PE, MS_PE, sqrt(MS_PE));
fprintf('intercept p0 = %.4f;  ybarF = %.4f, ybarC = %.4f\n', p_hat(1), ybarF, ybarC);

% standard error of an effect (pure error, df_PE)
se_eff = 2*sqrt(MS_PE/nF);
tcrit  = tinv(0.975, df_PE);
fprintf('SE(effect) = %.4f; t_crit = %.3f; least significant effect = %.4f\n', se_eff, tcrit, tcrit*se_eff);

yall = [yF; yC];
SST  = sum((yall - mean(yall)).^2);
fprintf('SST (12 runs, 11 df) = %.4f; sum of parts = %.4f\n', SST, sum(SS(2:end)) + SS_curv + SS_PE);

%% 4. Reduced (hierarchical) model: A, B, C, AB
keep  = [1 2 3 4 5];
p_red = p_hat(keep);
fprintf('\nReduced model (coded): SEI = %+.3f %+.3f*A %+.3f*B %+.3f*C %+.3f*AB\n', p_red);
fprintf('first-order prediction at center = %.3f; observed center mean = %.3f\n', p_red(1), ybarC);
for a = [-1 1]
    fprintf('effect of B at A=%+d: %+.3f\n', a, 2*(p_hat(3) + p_hat(5)*a));
end

% best corner of the cube according to the reduced model
best = -Inf;
for a = [-1 1], for b = [-1 1], for c = [-1 1]
    yp = p_red' * [1; a; b; c; a*b];
    if yp > best, best = yp; xb = [a b c]; end
end, end, end
fprintf('best corner (A,B,C) = (%d,%d,%d), predicted SEI = %.3f\n', xb, best);
