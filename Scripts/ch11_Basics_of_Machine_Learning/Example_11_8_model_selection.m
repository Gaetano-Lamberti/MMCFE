%% Example_11_8_model_selection.m
% Lesson 11 - Basics of Machine Learning, Example 11.8 (slides: section 9.8)
%
% Pseudo-experimental quasi-periodic data, fitted with two families of
% models that are linear in the parameters (Lesson 6):
%   - polynomial of degree m in the scaled variable u = 2x - 1   (P = m + 1)
%   - truncated Fourier series with K harmonics, period L = 1      (P = 2K + 1)
% The hyperparameter (m or K) is chosen with three criteria:
%   - R^2 on the training data (it cannot choose),
%   - corrected Akaike criterion AICc (Lesson 8),
%   - 5-fold cross-validation RMSE (9.6).
% A test set, kept aside from the start, is used once at the end.
%
% NOTE: MATLAB's random generator differs from NumPy's, so the noise, the
% split and the folds differ from the Python version: the numbers change,
% the conclusions do not.
% Single self-contained file: the helper functions are at the end.
% Requires the Statistics and Machine Learning Toolbox (cvpartition).

clear; clc; close all

%% Pseudo-experimental data
ftrue = @(x) sin(2*pi*x) + 0.5*sin(2*pi*2.7*x) + 0.5*x;   % known truth
N = 60; sigma = 0.10; rng(1);
x = linspace(0, 1, N)';                     % equally spaced: a designed experiment
y = ftrue(x) + sigma*randn(N, 1);           % measurement error

idx = randperm(N); ntest = N/5;              % 20 % kept aside as test set
ite = sort(idx(1:ntest)); itr = sort(idx(ntest+1:end));
xtr = x(itr); ytr = y(itr); xte = x(ite); yte = y(ite);

%% The two families
L = 1;                                       % period of the Fourier series
Xpoly = @(x, m) (2*x - 1).^(0:m);            % columns 1, u, ..., u^m
families = {'Polynomial', @(x, h) Xpoly(x, h), 0:15, 'm';
            'Fourier',    @(x, h) Xfourier(x, h, L), 0:10, 'K'};

cvk = cvpartition(numel(ytr), 'KFold', 5);   % the same folds for every model
res = struct();
for f = 1:size(families, 1)
    name = families{f, 1}; B = families{f, 2}; hs = families{f, 3};
    T = zeros(numel(hs), 7);                 % h, P, R2, AICc, RMSE_train, RMSE_CV, RMSE_test
    for i = 1:numel(hs)
        h = hs(i); X = B(xtr, h); n = numel(ytr); P = size(X, 2);
        p = X \ ytr;                         % linear least squares (Lesson 6)
        r = ytr - X*p; sse = r'*r;
        R2 = 1 - sse/sum((ytr - mean(ytr)).^2);
        aicc = n*log(sse/n) + 2*P + 2*P*(P + 1)/(n - P - 1);
        e = [];                              % 5-fold cross-validation, eq. (28)
        for j = 1:cvk.NumTestSets
            tr = training(cvk, j); va = test(cvk, j);
            pj = B(xtr(tr), h) \ ytr(tr);
            e = [e; ytr(va) - B(xtr(va), h)*pj];   %#ok<AGROW>
        end
        T(i, :) = [h, P, R2, aicc, sqrt(mean(r.^2)), sqrt(mean(e.^2)), sqrt(mean((yte - B(xte, h)*p).^2))];
    end
    res.(name) = T;
    fprintf('\n%s\n%4s %3s %8s %9s %11s %9s %10s\n', name, families{f, 4}, 'P', 'R2', 'AICc', 'RMSE_train', 'RMSE_CV', 'RMSE_test');
    fprintf('%4d %3d %8.4f %9.2f %11.4f %9.4f %10.4f\n', T');
    [~, ia] = min(T(:, 4)); [~, ic] = min(T(:, 6));
    fprintf('chosen by AICc: %s = %d; chosen by cross-validation: %s = %d; test RMSE: %.4f (sigma = %.2f)\n', ...
            families{f, 4}, T(ia, 1), families{f, 4}, T(ic, 1), T(ic, 7), sigma);
end

%% Figures
figure('Position', [100 100 1200 400]);
cols = {[0.12 0.31 0.75], [0.88 0.48 0]};
titles = {'R^2 on the training data', 'AICc', 'RMSE'};
for k = 1:3
    subplot(1, 3, k); hold on; grid on
    for f = 1:2
        T = res.(families{f, 1});
        switch k
            case 1, plot(T(:, 2), T(:, 3), '-o', 'Color', cols{f}, 'MarkerSize', 4)
            case 2, plot(T(:, 2), T(:, 4), '-o', 'Color', cols{f}, 'MarkerSize', 4)
            case 3, semilogy(T(:, 2), T(:, 6), '-o', 'Color', cols{f}, 'MarkerSize', 4);
                    semilogy(T(:, 2), T(:, 7), ':', 'Color', cols{f}, 'LineWidth', 1.5);
                    set(gca, 'YScale', 'log'); yline(sigma, '--', '\sigma');
        end
    end
    xlabel('number of parameters P'); title(titles{k})
end
subplot(1, 3, 1); legend('Polynomial (m)', 'Fourier (K)', 'Location', 'southeast')

xe = linspace(-0.15, 1.15, 800)';
figure; hold on; grid on
plot(xe, ftrue(xe), 'k--')
for f = 1:2
    T = res.(families{f, 1}); [~, ic] = min(T(:, 6)); h = T(ic, 1);
    B = families{f, 2}; p = B(xtr, h) \ ytr;
    plot(xe, B(xe, h)*p, '-', 'Color', cols{f}, 'LineWidth', 2)
end
plot(xtr, ytr, 'k.', 'MarkerSize', 12); ylim([-2.6 2.8]); xline(0); xline(1)
xlabel('x'); ylabel('y'); legend('truth', 'Polynomial', 'Fourier', 'Location', 'northwest')

%% ------------------------------------------------------------------ local functions
function X = Xfourier(x, K, L)
% Columns 1, cos(k w x), sin(k w x), k = 1..K, with w = 2 pi / L
w = 2*pi/L; X = ones(numel(x), 1 + 2*K);
for k = 1:K
    X(:, 2*k) = cos(k*w*x); X(:, 2*k + 1) = sin(k*w*x);
end
end
