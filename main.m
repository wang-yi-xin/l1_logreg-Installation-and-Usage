clear; clc;

train_exe    = 'l1_logreg-0.8.2/src_c/l1_logreg_train';
classify_exe = 'l1_logreg-0.8.2/src_c/l1_logreg_classify';

% file = 'dataset-1-9.xlsx';
file = 'dataset-5-5.xlsx';

trainTbl = readtable(file, 'Sheet', 'Train');
testTbl  = readtable(file, 'Sheet', 'Test');

n = 20; % n: 特征数量，根据数据修改
Xtrain = table2array(trainTbl(:, 1:n)); 
ytrain = trainTbl.Y;

Xtest = table2array(testTbl(:, 1:n));
ytest = testTbl.Y;

lambda = 0.01; % 正则项参数，越大越稀疏
%% Train
model = train_l1_logreg(Xtrain, ytrain, lambda, train_exe, true);
[~, acc_train] = test_l1_logreg(Xtrain, ytrain, model, classify_exe);
fprintf('Train accuracy = %.2f%%\n', 100*acc_train);

%% Test
[pred_test, acc_test] = test_l1_logreg(Xtest, ytest, model, classify_exe);
fprintf('Test  accuracy = %.2f%%\n', 100*acc_test);



