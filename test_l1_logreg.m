function [pred, acc, score, prob] = test_l1_logreg(Xtest, ytest, model, classify_exe)
% pred: predicted labels
% acc : accuracy
% score: Xtest*w + q
% prob : sigmoid(score)

    ytest = ytest(:);
    u = unique(ytest);
    if all(ismember(u, [0 1]))
        ytest_pm = 2*ytest - 1;
        label_style = '01';
    elseif all(ismember(u, [-1 1]))
        ytest_pm = ytest;
        label_style = 'pm1';
    else
        error('ytest must be in {0,1} or {-1,1}.');
    end

    if ~isempty(classify_exe) && classify_exe(1) == '~'
        home_dir = getenv('HOME');
        if isempty(home_dir), home_dir = getenv('USERPROFILE'); end
        classify_exe = fullfile(home_dir, classify_exe(3:end));
    end

    tx = [tempname '.mtx'];
    mf = [tempname '.mtx'];
    rf = [tempname '.mtx'];

    c = onCleanup(@() cleanup_temp({tx, mf, rf}));

    mmwrite(tx, Xtest);
    mmwrite(mf, model(:));

    cmd = sprintf('"%s" "%s" "%s" "%s"', classify_exe, mf, tx, rf);
    [status, out] = system(cmd);
    if status ~= 0
        error('Testing failed:\n%s', out);
    end

    pred = mmread(rf);
    pred = pred(:);

    q = model(1);
    w = model(2:end);
    score = Xtest * w + q;
    prob = 1 ./ (1 + exp(-score));

    acc = mean(pred == ytest_pm);

    if strcmp(label_style, '01')
        pred = (pred + 1) / 2;
    end
end

function cleanup_temp(files)
    for i = 1:numel(files)
        if exist(files{i}, 'file')
            delete(files{i});
        end
    end
end