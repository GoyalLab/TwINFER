function fit_one(here, method, dirname, L, R, alpha_min)
% One fit with the authors' code. dirname: expr.csv (header, genes x cells, cells in time order), time.csv.
% Writes W.csv: genes x genes, ROW = REGULATOR, COLUMN = TARGET, larger = stronger; GRNVBEM also sign.csv (weight).
here = char(here); ext = getenv('MATLAB_METHODS_CODE'); cd(dirname); t0 = tic; rng(0, 'twister');   % named, because GRNVBEM and SINGE leave MATLAB's legacy generator on
switch method
 case 'GRISLI'
  addpath([ext '/authors_code/GRISLI'], [ext '/build']);
  Y = dlmread('expr.csv', ',', 1, 1); t = dlmread('time.csv'); G = size(Y,1); assert(issorted(t) && numel(unique(t)) > 1);
  Alpha = @(Kx,Dt,sigx,sigt)exp(-(Kx.^2)/(2*sigx^2)).*exp(-(Dt.^2)/(2*sigt^2)).*(Dt.^2);      % the authors' kernel (demo_GRISLI_denovo_analysis.m)
  W = (G*G - Compute_A_app_wo_ref([t(:) Y'], min(L,G), Alpha, R, alpha_min))';                % authors: rank 1 = strongest, rows = targets
 case 'GRNVBEM'
  addpath([ext '/authors_code/GRNVBEM/FUNCTIONS']); addpath([ext '/build'], '-begin');        % build/uigetfile.m replaces the file dialog
  setenv('GRNVBEM_INPUT', fullfile(dirname, 'expr.csv'));
  evalin('base', fileread([ext '/authors_code/GRNVBEM/INFERENCE.m']));
  m = evalin('base', 'mu_x'); s = evalin('base', 'SIGMA_x'); w = evalin('base', 'mu_w'); G = numel(m); W = zeros(G);
  for i = 1:G, W(:,i) = POSTERIOR(m{i}, s{i}); end                                              % all pairs: the authors' output file keeps only probability >= 0.5
  dlmwrite('sign.csv', [w{:}], 'precision', 10);
 case 'SINGE'
  addpath([ext '/authors_code/SINGE/code'], [ext '/authors_code/glmnet_matlab']);
  % log(1 + x): the authors' advice for counts with --family gaussian (USAGE.md)
  X = sparse(log(1 + dlmread('expr.csv', ',', 1, 1))); ptime = dlmread('time.csv')'; G = size(X,1); assert(issorted(ptime));
  gene_list = arrayfun(@(i)sprintf('G%d',i), (1:G)', 'uni', 0); save('data.mat','X','ptime','-v7.3'); save('gene_list.mat','gene_list');
  e = SINGE('data.mat', 'gene_list.mat', 'out', [here '/singe_hyperparameters.txt']);
  h = strsplit(strtrim(fileread([here '/singe_hyperparameters.txt'])), char(10)); assert(numel(dir('out/AdjMatrix*.mat')) == 5*numel(h), 'SINGE: missing settings');   % 5 lambdas per line
  W = zeros(G); f = @(c) cellfun(@(s)str2double(s(2:end)), cellstr(string(c)));                 % the authors' list has only pairs with a score above 0
  W(sub2ind([G G], f(e.Regulator), f(e.Target))) = e.SINGE_Score;
end
dlmwrite('W.csv', W, 'precision', 12); fid = fopen('seconds.txt','w'); fprintf(fid,'%.1f\n',toc(t0)); fclose(fid);
end
