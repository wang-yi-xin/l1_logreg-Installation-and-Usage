function model = train_l1_logreg(Xtrain, ytrain, lambda, train_exe, use_standardize)
% model = [intercept; coefficients]

    if nargin < 5
        use_standardize = true;
    end

    ytrain = ytrain(:);
    u = unique(ytrain);
    if all(ismember(u, [0 1]))
        ytrain = 2*ytrain - 1;
    elseif ~all(ismember(u, [-1 1]))
        error('ytrain must be in {0,1} or {-1,1}.');
    end

    if ~isempty(train_exe) && train_exe(1) == '~'
        home_dir = getenv('HOME');
        if isempty(home_dir), home_dir = getenv('USERPROFILE'); end
        train_exe = fullfile(home_dir, train_exe(3:end));
    end

    tx = [tempname '.mtx'];
    tb = [tempname '.mtx'];
    mf = [tempname '.mtx'];

    c = onCleanup(@() cleanup_temp({tx, tb, mf}));

    mmwrite(tx, Xtrain);
    mmwrite(tb, ytrain);

    if use_standardize
        cmd = sprintf('"%s" -s "%s" "%s" %.16g "%s"', ...
            train_exe, tx, tb, lambda, mf);
    else
        cmd = sprintf('"%s" "%s" "%s" %.16g "%s"', ...
            train_exe, tx, tb, lambda, mf);
    end

    [status, out] = system(cmd);
    if status ~= 0
        error('Training failed:\n%s', out);
    end

    model = mmread(mf);
    model = model(:);
end

function cleanup_temp(files)
    for i = 1:numel(files)
        if exist(files{i}, 'file')
            delete(files{i});
        end
    end
end