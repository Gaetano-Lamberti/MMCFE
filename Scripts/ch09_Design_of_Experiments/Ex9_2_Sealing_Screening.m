% Ex9_2_Sealing_Screening.m
% Lesson 9 - Design of Experiments, Example 9.2
% Screening of six factors with a 2^(6-2) fractional factorial (resolution IV, 16 runs):
% seal strength of snack bags on a vertical form-fill-seal (VFFS) packaging line.
%
% Factors (coded -1 / +1):
%   A = jaw temperature   130 / 160 degC
%   B = dwell time        0.30 / 0.60 s
%   C = jaw pressure      2 / 4 bar
%   D = film supplier     S1 / S2  (qualitative)
%   E = cooling air       off / on (qualitative)
%   F = line speed        40 / 60 bags/min
% Generators: E = ABC, F = BCD  ->  defining relation I = ABCE = BCDF = ADEF
% Response: seal strength y [N/15 mm]
%
% Unreplicated design: active effects found with a half-normal plot and
% Lenth's method. Same data and numbers as the Python version.
% Requires tinv/norminv (Statistics and Machine Learning Toolbox); any other
% software giving t and normal quantiles works just as well.

clear; clc; close all;

%% 1. Design: full 2^4 in A,B,C,D (standard order) + generated columns E,F
[a, b, c, d] = ndgrid([-1 1], [-1 1], [-1 1], [-1 1]);   % A changes fastest
A = a(:); B = b(:); C = c(:); D = d(:);
E = A.*B.*C;
F = B.*C.*D;
Xf = [A B C D E F];
y  = [13.0 16.2 14.4 21.4 14.0 17.2 15.2 22.5 ...
      15.5 18.2 16.9 24.7 16.4 18.7 16.5 23.8]';
N  = numel(y);
letters = 'ABCDEF';

%% 2. Alias chains: group all words up to order 3 that give the same column
words = {};
for r = 1:3
    cmb = nchoosek(1:6, r);
    for i = 1:size(cmb,1), words{end+1} = letters(cmb(i,:)); end %#ok<SAGROW>
end
chainCols = []; chainLab = {};
for i = 1:numel(words)
    col = wordColumn(words{i}, Xf, letters);
    found = false;
    for k = 1:size(chainCols,2)
        if isequal(col, chainCols(:,k))
            chainLab{k} = [chainLab{k} ' = ' words{i}]; found = true; break
        elseif isequal(-col, chainCols(:,k))
            chainLab{k} = [chainLab{k} ' = -' words{i}]; found = true; break
        end
    end
    if ~found, chainCols(:,end+1) = col; chainLab{end+1} = words{i}; end %#ok<SAGROW>
end
m = size(chainCols, 2);
fprintf('Estimable alias chains (up to 3-factor terms): %d\n', m);

%% 3. Effects (orthogonal columns): effect = 2 * column' * y / N
eff = 2*chainCols'*y/N;

%% 4. Lenth's method
s0    = 1.5*median(abs(eff));
PSE   = 1.5*median(abs(eff(abs(eff) < 2.5*s0)));
dfL   = m/3;
ME    = tinv(0.975, dfL)*PSE;
gamma = (1 + 0.95^(1/m))/2;
SME   = tinv(gamma, dfL)*PSE;
fprintf('\nm = %d effects; s0 = %.3f; PSE = %.3f; ME = %.3f; SME = %.3f\n', m, s0, PSE, ME, SME);

[~, ord] = sort(abs(eff), 'descend');
fprintf('\nEffect (alias chain)                  estimate   |t_PSE|\n');
for i = ord'
    flag = '';
    if abs(eff(i)) > SME, flag = '  <-- active (> SME)';
    elseif abs(eff(i)) > ME, flag = '  <-- > ME'; end
    fprintf('%-38s %+8.3f  %6.2f%s\n', chainLab{i}, eff(i), abs(eff(i))/PSE, flag);
end
fprintf('\nGrand mean = %.3f\n', mean(y));

%% 5. Half-normal plot
[ae, idx] = sort(abs(eff));
q = norminv(0.5 + 0.5*((1:m)' - 0.5)/m);
figure; plot(ae, q, 'o'); hold on
xline(ME, '--', sprintf('ME = %.2f', ME));
xline(SME, ':', sprintf('SME = %.2f', SME));
for i = 1:m
    if ae(i) > ME, text(ae(i), q(i), ['  ' chainLab{idx(i)}]); end
end
xlabel('|effect| [N/15 mm]'); ylabel('half-normal quantile'); grid on

%% 6. Reduced model and predictions
Xr  = [ones(N,1) A B D A.*B];
p_r = Xr\y;
res = y - Xr*p_r;
s_r = sqrt(res'*res/(N - size(Xr,2)));
fprintf('\nReduced model p = [p0 pA pB pD pAB] = [%s], s = %.3f (df = %d)\n', ...
        num2str(p_r', '%.3f '), s_r, N - size(Xr,2));
for dd = [-1 1]
    fprintf('prediction at A=+1, B=+1, D=%+d: %.2f N/15 mm\n', dd, [1 1 1 dd 1]*p_r);
end
fprintf('prediction at A=-1, B=-1, D=-1 (worst): %.2f N/15 mm\n', [1 -1 -1 -1 1]*p_r);

%% Local function -----------------------------------------------------------
function col = wordColumn(word, Xf, letters)
% Column of the model matrix for a word (e.g. 'ABE' = A.*B.*E)
col = ones(size(Xf,1),1);
for ch = word
    col = col.*Xf(:, letters == ch);
end
end
