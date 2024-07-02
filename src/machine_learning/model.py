from sklearn.model_selection import GridSearchCV


class MLModel:
    def __init__(self, model, param_grid=None, cv=5):
        self.model = model
        self.param_grid = param_grid if param_grid is not None else {}
        self.cv = cv
        self.model_name = type(model).__name__

    def fit(self, x_train, y_train,**kwargs):
        self.model, result = self._gridsearch_cv(x_train, y_train,**kwargs)
        return result

    def predict(self, x_test):
        return self.model.predict(x_test)
    
    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)
    
    def _gridsearch_cv(self, X, Y,**kwargs):

        grid_search = GridSearchCV(self.model,self.param_grid, cv = self.cv)
        grid_search.fit(X, Y,**kwargs)

        return grid_search.best_estimator_, {"best_params": str(grid_search.best_params_),
                                             "best_score": grid_search.best_score_}
