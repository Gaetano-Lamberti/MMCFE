% Ex10_2_Extrusion_CCD.m
% Lesson 10 - Response Surface Methodology, Example 10.2
% Second-order model, canonical analysis and multi-response optimization:
% extruded breakfast cereal (continuation of Example 9.1).
%
% The 2^3 + 4 center points of Example 9.1 (block 1) showed significant
% curvature. They are augmented, in a second production day (block 2),
% with 6 axial points and 2 more center points -> central composite design
% (CCD) in two orthogonal blocks, 20 runs, alpha = sqrt(8/3) = 1.633.
%
% Factors (natural units X -> coded x = (X - X0)/dX):
%   x1 = barrel temperature T_b   140 / 155 / 170 degC   (axial 130.5 / 179.5)
%   x2 = feed moisture w           16 /  19 /  22 % w.b.  (axial 14.1 / 23.9)
%   x3 = screw speed N            250 / 300 / 350 rpm    (axial 218 / 382)
% Responses: sectional expansion index SEI [-]  (maximize)
%            Browning Index BI [-]  (smaller is better: ideal <= 36, unacceptable >= 40)
%
% Notation as in the slides: y = X p + e, p_hat = (X'X)^-1 X'y,
% y_hat = p0 + x'b + x'Bx.
% Data are pseudo-experimental (known truth + noise), typed in here.
% Single self-contained file: helper functions are at the end.
% Desirability: the Python version uses SLSQP; here fminsearch with a
% penalty for the spherical region (base MATLAB). Same optimum to ~3 digits.

clear; clc; close all

%% 1. Design and data
a = sqrt(8/3);                                  % alpha for orthogonal blocking
xF = [-1 -1 -1; 1 -1 -1; -1 1 -1; 1 1 -1; -1 -1 1; 1 -1 1; -1 1 1; 1 1 1];
xC1 = zeros(4, 3);
xA = [-a 0 0; a 0 0; 0 -a 0; 0 a 0; 0 0 -a; 0 0 a];
xC2 = zeros(2, 3);
x = [xF; xC1; xA; xC2];
blk = [-ones(12, 1); ones(8, 1)];               % block 1 = Example 9.1, block 2 = day 2
N = size(x, 1);
SEI = [3.19 4.13 2.50 2.67 3.61 4.48 2.88 3.18 ...   % factorial (Ex. 9.1)
       3.58 3.55 3.63 3.69 ...                       % centers   (Ex. 9.1)
       2.85 3.80 4.08 2.43 3.18 3.88 ...             % axial     (day 2)
       3.72 3.72]';                                  % centers   (day 2)
BI = [31.4 42.1 27.0 33.6 35.9 47.0 29.0 38.2 ...
      34.5 33.9 35.1 34.5 ...
      28.9 41.5 41.3 28.8 32.3 36.0 ...
      33.6 35.5]';
X0 = [155 19 300]; dX = [15 3 50];
names = {'I', 'Block', 'x1', 'x2', 'x3', 'x1x2', 'x1x3', 'x2x3', 'x1^2', 'x2^2', 'x3^2'};

X = model_matrix(x, blk);
fprintf('natural levels of the axial points: %s / %s\n', mat2str(X0 - a*dX, 4), mat2str(X0 + a*dX, 4));
Xc = X(:, 2:end) - mean(X(:, 2:end));
fprintf('block column orthogonal to all model terms: %d\n', all(abs(Xc(:,1)' * Xc(:,2:end)) < 1e-10));

%% 2. Full and reduced second-order models (ANOVA, lack of fit, AICc)
center = all(x == 0, 2);
FULL = 1:11;
analyse(SEI, 'SEI - full second-order model', FULL, X, names, center, blk);
analyse(BI,  'BI - full second-order model',  FULL, X, names, center, blk);
% reduced (hierarchical) models chosen by AICc, Lesson 8
%   SEI: drop x1x3 and x2x3;   BI: blocks + linear + x1x2
COLS_S = [1 2 3 4 5 6 9 10 11];
COLS_B = [1 2 3 4 5 6];
[pS, MSE_S, dfE_S, XtXi_S] = analyse(SEI, 'SEI - reduced model', COLS_S, X, names, center, blk);
[pB, MSE_B, dfE_B, XtXi_B] = analyse(BI,  'BI - reduced model',  COLS_B, X, names, center, blk);

%% 3. Canonical analysis of the SEI surface
[b, B] = bB(pS);
xs = -0.5 * (B \ b);
ys = pS(1) + 0.5 * xs' * b;
[M, L] = eig(B); [lam, idx] = sort(diag(L)); M = M(:, idx);
fprintf('\n================ Canonical analysis (SEI) ================\n');
disp('b ='); disp(b'); disp('B ='); disp(B);
fprintf('stationary point x_s = %s, |x_s| = %.2f, natural: %s\n', mat2str(xs', 4), norm(xs), ...
        mat2str(X0 + xs'.*dX, 4));
fprintf('y_hat(x_s) = %.3f\n', ys);
fprintf('eigenvalues lambda = %s\n', mat2str(lam', 4));
disp('eigenvectors (columns of M):'); disp(M);
fprintf('-> all lambda < 0: maximum, but x_s lies far outside the region (|x_s| >> alpha)\n');
fprintf('   small |lambda| -> elongated (rising) ridge: optimize inside the region\n');

%% 4. Ridge analysis: maximize y_hat on spheres of radius R  ((B - mu I) x = -b/2)
fprintf('\nRidge analysis (SEI):  R     mu      x1      x2      x3     y_hat\n');
x_of_mu = @(mu) (B - mu*eye(3)) \ (-0.5*b);
for R = [0.25 0.5 0.75 1.0 1.25 1.5 a]
    mu = fzero(@(m) norm(x_of_mu(m)) - R, [max(lam) + 1e-9, 50]);
    xr = x_of_mu(mu);
    fprintf('                    %5.3f  %6.3f  %6.3f  %6.3f  %6.3f  %6.3f\n', R, mu, xr, ...
            pS(1) + xr'*b + xr'*B*xr);
end

%% 5. Multi-response optimization: desirability (Derringer-Suich)
d_max = @(y, L, T) min(max((y - L) / (T - L), 0), 1);     % larger is better, s = 1
d_min = @(y, T, U) min(max((U - y) / (U - T), 0), 1);     % smaller is better, t = 1
pred = @(p, xx) model_matrix(xx(:)', 0) * p;               % block at its average (0)
D = @(xx) sqrt(d_max(pred(pS, xx), 3.0, 4.5) * d_min(pred(pB, xx), 36, 40));
penalty = @(xx) 1e3 * max(0, xx(:)'*xx(:) - a^2);          % stay inside the CCD sphere
obj = @(xx) -D(xx) + penalty(xx);
rng(1); best = Inf; xo = zeros(3, 1);
opts = optimset('TolX', 1e-8, 'TolFun', 1e-10, 'MaxFunEvals', 5000, 'MaxIter', 5000);
for s = 1:40                                               % multistart
    [xx, f] = fminsearch(obj, 2*rand(3, 1) - 1, opts);
    if f < best, best = f; xo = xx; end
end
yS = pred(pS, xo); yB = pred(pB, xo);
fprintf('\n================ Desirability ================\n');
fprintf('optimum (coded) x = %s, |x| = %.3f\n', mat2str(xo', 3), norm(xo));
fprintf('optimum (natural): T_b = %.1f degC, w = %.1f %%, N = %.0f rpm\n', X0 + xo'.*dX);
fprintf('SEI = %.3f, BI = %.2f, d_SEI = %.3f, d_BI = %.3f, D = %.3f\n', yS, yB, ...
        d_max(yS, 3, 4.5), d_min(yB, 36, 40), D(xo));
% SEI-only optimum inside the sphere = end of the ridge path (R = alpha)
mu = fzero(@(m) norm(x_of_mu(m)) - a, [max(lam) + 1e-9, 50]); xr = x_of_mu(mu);
fprintf('SEI-only optimum (coded): %s, SEI = %.3f, BI = %.2f\n', mat2str(xr', 3), ...
        pred(pS, xr), pred(pB, xr));

%% 6. Prediction intervals at the recommended point (confirmation runs)
x0 = model_matrix(xo', 0)';
tq = tinv(0.975, dfE_S); half = tq * sqrt(MSE_S * (1 + x0' * XtXi_S * x0));
fprintf('95%% prediction interval for a confirmation run, SEI: %.2f +/- %.2f\n', x0'*pS, half);
tq = tinv(0.975, dfE_B); half = tq * sqrt(MSE_B * (1 + x0' * XtXi_B * x0));
fprintf('95%% prediction interval for a confirmation run, BI: %.2f +/- %.2f\n', x0'*pB, half);

%% 7. Figure: overlaid contours in the (x1, x2) plane at the optimal x3
g = linspace(-a, a, 121); [G1, G2] = meshgrid(g, g);
P = [G1(:), G2(:), xo(3)*ones(numel(G1), 1)];
ZS = reshape(model_matrix(P, zeros(size(P, 1), 1)) * pS, size(G1));
ZB = reshape(model_matrix(P, zeros(size(P, 1), 1)) * pB, size(G1));
figure
[c1, h1] = contour(G1, G2, ZS, 2.4:0.2:4.6, 'b'); clabel(c1, h1); hold on
[c2, h2] = contour(G1, G2, ZB, [36 40], 'r--', 'LineWidth', 1.5); clabel(c2, h2);
plot(xo(1), xo(2), 'kp', 'MarkerSize', 14, 'MarkerFaceColor', 'k')
xlabel('x1 (barrel temperature, coded)'); ylabel('x2 (feed moisture, coded)')
title(sprintf('SEI (blue) and BI (red), x3 = %.2f', xo(3))); axis equal

%% ------------------------------------------------------------------------
%  Local functions
%  ------------------------------------------------------------------------
function X = model_matrix(x, blk)
% columns: I, Block, x1, x2, x3, x1x2, x1x3, x2x3, x1^2, x2^2, x3^2
x1 = x(:,1); x2 = x(:,2); x3 = x(:,3);
X = [ones(size(x,1),1), blk(:), x1, x2, x3, x1.*x2, x1.*x3, x2.*x3, x1.^2, x2.^2, x3.^2];
end

function [SS, df] = pure_error(y, center, blk)
% center points, deviations from their own block mean
SS = 0; df = 0;
for b = [-1 1]
    yc = y(center & blk == b); SS = SS + sum((yc - mean(yc)).^2); df = df + numel(yc) - 1;
end
end

function SSE = SSE_of(cols, X, y)
Xs = X(:, cols); p = Xs \ y; SSE = sum((y - Xs*p).^2);
end

function [b, B] = bB(p)
b = p(3:5);
B = [p(9), p(6)/2, p(7)/2; p(6)/2, p(10), p(8)/2; p(7)/2, p(8)/2, p(11)];
end

function [pfull, MSE, dfE, XtXi_full] = analyse(y, label, cols, X, names, center, blk)
% Fit the model made of the columns 'cols' of X; ANOVA by groups of terms
% (extra sums of squares, only for the full model), lack of fit,
% coefficients, R2, R2adj, R2pred (PRESS) and AICc (Lesson 8).
N = numel(y);
fprintf('\n================ %s ================\n', label);
Xs = X(:, cols);
XtXi = inv(Xs' * Xs); p = XtXi * Xs' * y; r = y - Xs*p;
SSE = r'*r; dfE = N - numel(cols); MSE = SSE / dfE;
[SSPE, dfPE] = pure_error(y, center, blk); SSLOF = SSE - SSPE; dfLOF = dfE - dfPE;
fprintf('Source        SS        df    MS        F        p-value\n');
if numel(cols) == 11
    S0 = SSE_of(1, X, y); S1 = SSE_of(1:2, X, y); S2 = SSE_of(1:5, X, y); S3 = SSE_of(1:8, X, y);
    rows = {'Blocks', S0 - S1, 1; 'Linear', S1 - S2, 3; 'Interaction', S2 - S3, 3; 'Quadratic', S3 - SSE, 3};
    for i = 1:4
        F = rows{i,2} / rows{i,3} / MSE;
        fprintf('%-12s %9.4f  %3d  %9.4f  %7.2f  %8.4f\n', rows{i,1}, rows{i,2}, rows{i,3}, ...
                rows{i,2}/rows{i,3}, F, 1 - fcdf(F, rows{i,3}, dfE));
    end
end
F_LOF = (SSLOF / dfLOF) / (SSPE / dfPE);
fprintf('%-12s %9.4f  %3d  %9.4f\n', 'Residual', SSE, dfE, MSE);
fprintf('%-12s %9.4f  %3d  %9.4f  %7.2f  %8.4f\n', '  Lack of fit', SSLOF, dfLOF, SSLOF/dfLOF, ...
        F_LOF, 1 - fcdf(F_LOF, dfLOF, dfPE));
fprintf('%-12s %9.4f  %3d  %9.4f\n', '  Pure error', SSPE, dfPE, SSPE/dfPE);
SST = sum((y - mean(y)).^2);
fprintf('%-12s %9.4f  %3d\n', 'Total', SST, N - 1);
se = sqrt(MSE * diag(XtXi)); t = p ./ se;
fprintf('\nterm     coeff      SE       t       p-value\n');
for j = 1:numel(cols)
    fprintf('%-6s %9.4f  %7.4f  %7.2f  %8.4f\n', names{cols(j)}, p(j), se(j), t(j), ...
            2*(1 - tcdf(abs(t(j)), dfE)));
end
h = diag(Xs * XtXi * Xs'); PRESS = sum((r ./ (1 - h)).^2);
R2 = 1 - SSE/SST; R2a = 1 - MSE/(SST/(N-1)); R2p = 1 - PRESS/SST;
kp = numel(cols) + 1;                                % parameters incl. sigma
AICc = N*log(SSE/N) + 2*kp + 2*kp*(kp + 1)/(N - kp - 1);
fprintf('s = %.4f; R2 = %.4f; R2adj = %.4f; R2pred = %.4f; AICc = %.2f; max leverage = %.3f\n', ...
        sqrt(MSE), R2, R2a, R2p, AICc, max(h));
pfull = zeros(11, 1); pfull(cols) = p;               % zeros for dropped terms
XtXi_full = zeros(11); XtXi_full(cols, cols) = XtXi;
end
