"""Group 20 - Steel Plates Faults.

Feature-engineering helpers of the Week 2 pipeline, kept in a module so that the saved
pipeline (model.joblib) can be loaded by the Streamlit app.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAW_NUM = ["X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum", "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
           "Sum_of_Luminosity", "Minimum_of_Luminosity", "Maximum_of_Luminosity", "Length_of_Conveyer", "Steel_Plate_Thickness"]
STEEL = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
INDICES = ["Edges_Index", "Empty_Index", "Square_Index", "Outside_X_Index", "Edges_X_Index", "Edges_Y_Index",
           "Outside_Global_Index", "LogOfAreas", "Log_X_Index", "Log_Y_Index", "Orientation_Index",
           "Luminosity_Index", "SigmoidOfAreas"]
FEATURES = RAW_NUM[:11] + STEEL + ["Steel_Plate_Thickness"] + INDICES       # the 27 input columns, UCI order
DUPLICATES = ["LogOfAreas", "Log_X_Index", "Log_Y_Index", "Luminosity_Index"]
KEPT_INDICES = [c for c in INDICES if c not in DUPLICATES]
# strictly positive training columns with skew > 2 (computed on the Week 2 training split)
HEAVY_TAILED = ["Y_Minimum", "Y_Maximum", "Pixels_Areas", "X_Perimeter", "Y_Perimeter",
                "Sum_of_Luminosity", "Steel_Plate_Thickness", "Outside_X_Index"]


def column_diff(X):    return X[:, [0]] - X[:, [1]]
def column_ratio(X):   return X[:, [0]] / X[:, [1]]
def bbox_aspect(X):    return (X[:, [1]] - X[:, [0]]) / (X[:, [3]] - X[:, [2]])          # width / height
def compactness(X):    return 4 * np.pi * X[:, [0]] / (X[:, [1]] + X[:, [2]]) ** 2       # 4*pi*A / P^2


def one_name(function_transformer, feature_names_in):
    return ["value"]


def new_feature(function, log = False):
    steps = [SimpleImputer(strategy = "median"), FunctionTransformer(function, feature_names_out = one_name)]
    if log:
        steps.append(FunctionTransformer(np.log, feature_names_out = "one-to-one"))
    return make_pipeline(*steps, StandardScaler())


def build_preprocessing(index_cols, fix_correlated = False, log_tails = False, add_shape = False):
    num_pipeline = make_pipeline(SimpleImputer(strategy = "median"), StandardScaler())
    log_pipeline = make_pipeline(SimpleImputer(strategy = "median"), FunctionTransformer(np.log, feature_names_out = "one-to-one"), StandardScaler())
    cat_pipeline = make_pipeline(SimpleImputer(strategy = "most_frequent"), OneHotEncoder(drop = "if_binary", handle_unknown = "ignore"))
    num = RAW_NUM + index_cols + ([] if fix_correlated else STEEL)
    transformers = []
    if fix_correlated:
        transformers += [("width",  new_feature(column_diff, log = True), ["X_Maximum", "X_Minimum"]),
                         ("height", new_feature(column_diff, log = True), ["Y_Maximum", "Y_Minimum"]),
                         ("lum_px", new_feature(column_ratio), ["Sum_of_Luminosity", "Pixels_Areas"]),
                         ("cat", cat_pipeline, ["TypeOfSteel_A300"])]
        num = [c for c in num if c not in ["X_Maximum", "Y_Maximum", "Sum_of_Luminosity"]]
    if add_shape:
        transformers += [("aspect",   new_feature(bbox_aspect, log = True), ["X_Minimum", "X_Maximum", "Y_Minimum", "Y_Maximum"]),
                         ("compact",  new_feature(compactness, log = True), ["Pixels_Areas", "X_Perimeter", "Y_Perimeter"]),
                         ("contrast", new_feature(column_diff), ["Maximum_of_Luminosity", "Minimum_of_Luminosity"])]
    if log_tails:
        logged = [c for c in HEAVY_TAILED if c in num]
        transformers.append(("log", log_pipeline, logged))
        num = [c for c in num if c not in logged]
    transformers.append(("num", num_pipeline, num))
    return ColumnTransformer(transformers)


def candidate_preprocessing():
    return build_preprocessing(KEPT_INDICES, fix_correlated = True, log_tails = True, add_shape = True)


def mi_score(X, y):
    return mutual_info_classif(X, y, random_state = 42)


def model_pipeline(model, k = 25):
    return Pipeline([("preprocessing", candidate_preprocessing()),
                     ("selector", SelectKBest(mi_score, k = k)),
                     ("model", model)])


# ---------------------------------------------------------------- display helpers for SHAP
def pretty(name):
    group, feature = name.split("__", 1)
    if feature == "value":
        return {"compact": "compactness"}.get(group, group)
    return feature.replace("TypeOfSteel_A300_1", "TypeOfSteel_A300")


def display_values(fitted, X):
    """Values of the model's features before the final scaler, logs undone (pixels, mm, raw indices)."""
    blocks = []
    for name, transformer, cols in fitted["preprocessing"].transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        steps = transformer.steps
        part = Pipeline(steps[:-1]).transform(X[cols]) if isinstance(steps[-1][1], StandardScaler) else transformer.transform(X[cols])
        part = np.asarray(part.toarray() if hasattr(part, "toarray") else part, dtype = float)
        if name in {"log", "width", "height", "aspect", "compact"}:
            part = np.exp(part)
        blocks.append(part)
    return np.hstack(blocks)[:, fitted["selector"].get_support()]
