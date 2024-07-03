from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV
from torch.utils.data import DataLoader, Dataset
# from xgboost import XGBRegressor

from ..self_logger.base import logger


class MLModel(object):
    def __init__(self, model_name, param_grid: dict = None, cv: int = 5):
        self.param_grid = param_grid if param_grid is not None else {}
        self.model_name = model_name
        self.cv = cv

        # if self.model_name == "xgboost":
        #     self.model = linear_model.LinearRegression()  # XGBRegressor()
        if self.model_name == "linear":
            self.model = linear_model.LinearRegression()
        elif self.model_name == "random_forest":
            self.model = RandomForestClassifier()
        elif self.model_name == "elasticnet":
            self.model = linear_model.ElasticNet()
        elif self.model_name == "logistic":
            self.model = linear_model.LogisticRegression()
        else:
            TypeError(f"{self.model_name} not support!")

        # check param grid
        GridSearchCV(self.model, self.param_grid, cv=self.cv)
        self.model_name = type(self.model).__name__

    def fit(self, x_train, y_train, **kwargs):
        self.model, result = self._gridsearch_cv(x_train, y_train, **kwargs)

        return result

    def eval(self, x_val, y_val):
        y_pred = self.predict(x_val)
        r2 = r2_score(y_val, y_pred)
        mae = mean_absolute_error(y_val, y_pred)
        result = {"r2": r2, "mae": mae}
        logger.info("eval result: ", result)
        return result

    def predict(self, x_test):
        return self.model.predict(x_test)

    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)

    def _gridsearch_cv(self, input_features, labels, **kwargs):
        logger.info(f"model: {self.model}; param_grid: \n{self.param_grid}")
        grid_search = GridSearchCV(self.model, self.param_grid, cv=self.cv)
        grid_search.fit(input_features, labels)
        # logger.info("Best Parameters: ", str(grid_search.best_params_))
        # logger.info("Best Score: ", str(grid_search.best_score_))
        best_model = grid_search.best_estimator_
        best_model.fit(input_features, labels)
        return best_model, {"best_params": str(grid_search.best_params_), "best score": grid_search.best_score_}


class MLTrainer:
    def __init__(
            self,
            model: MLModel,
            train_dataset=None,
            eval_dataset=None,
            cv=5,
    ):
        self.model: MLModel = model
        self.cv = cv
        self.train_dataset: Dataset = train_dataset
        self.eval_dataset: Dataset = eval_dataset
        self.model_name = self.model.model_name

    def fit(self, **kwargs):
        input_features, labels = self._data_collator(self.train_dataset)
        self.model, result = self.model.fit(input_features, labels, **kwargs)
        return result

    def eval(self, **kwargs):
        input_features, labels = self._data_collator(self.eval_dataset)
        _pred = self.predict(self.eval_dataset)
        r2 = r2_score(_pred, labels)
        mae = mean_absolute_error(_pred, labels)
        result = {"r2": r2, "mae": mae}
        logger.info("eval result: ", result)
        return result

    def predict(self, x_test: Dataset):
        input_features, labels = self._data_collator(x_test)
        return self.model.predict(input_features)

    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)

    def _data_collator(self, dataset: Dataset):
        loader = DataLoader(dataset, batch_size=len(dataset))
        input_features, labels = next(iter(loader))
        return input_features, labels
