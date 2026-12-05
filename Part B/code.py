{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": [],
      "authorship_tag": "ABX9TyOyQYsts1cHkfMbcF54Xp5l",
      "include_colab_link": true
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "view-in-github",
        "colab_type": "text"
      },
      "source": [
        "<a href=\"https://colab.research.google.com/github/renpavan/shanmukha-pavan-rentala-capstone-project/blob/main/Part_B.ipynb\" target=\"_parent\"><img src=\"https://colab.research.google.com/assets/colab-badge.svg\" alt=\"Open In Colab\"/></a>"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "import pandas as pd\n",
        "from pathlib import Path\n",
        "\n",
        "BASE_DIR = Path(\"/content/data\")\n",
        "\n",
        "subscribers = pd.read_csv(\n",
        "    BASE_DIR / \"/content/data/clean/subscribers.csv\"\n",
        ")\n",
        "\n",
        "recharges = pd.read_csv(\n",
        "    BASE_DIR / \"/content/data/clean/recharges.csv\"\n",
        ")\n",
        "\n",
        "print(subscribers.shape)\n",
        "print(recharges.shape)"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "16B_0A8y5WrO",
        "outputId": "55c84bfa-134e-40ad-f03b-87d7760ce4cc"
      },
      "execution_count": 9,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "(2400, 17)\n",
            "(12985, 6)\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "print(subscribers.columns.tolist())"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "iWCuvUgZ6JCE",
        "outputId": "39ccb33a-c5df-475a-c7c6-741f5adc4414"
      },
      "execution_count": 10,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "['subscriber_id', 'city', 'plan_id', 'tenure_months', 'age', 'payment_mode', 'auto_renew', 'add_on_count', 'monthly_recharge_inr', 'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 'channels_watched', 'support_calls_90d', 'closure_request_logged', 'next_cycle_recharge_inr', 'churned']\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "for col in subscribers.columns:\n",
        "    if \"churn\" in col.lower():\n",
        "        print(col)"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "0JTzGIUa6Sfk",
        "outputId": "13cf3f86-fafe-4b07-af7e-6347cb3a9d94"
      },
      "execution_count": 11,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "churned\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "y = subscribers[\"churned\"]"
      ],
      "metadata": {
        "id": "b3cpGrlg6XNw"
      },
      "execution_count": 12,
      "outputs": []
    },
    {
      "cell_type": "code",
      "execution_count": 13,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "eHy56--t4PU2",
        "outputId": "46eabb83-5731-480e-9810-86166c4f81a6"
      },
      "outputs": [
        {
          "output_type": "execute_result",
          "data": {
            "text/plain": [
              "['tenure_months',\n",
              " 'age',\n",
              " 'add_on_count',\n",
              " 'monthly_recharge_inr',\n",
              " 'hours_watched_per_week',\n",
              " 'hd_hours_per_week',\n",
              " 'sports_hours_per_week',\n",
              " 'channels_watched',\n",
              " 'support_calls_90d',\n",
              " 'n_success_6m',\n",
              " 'n_failed_6m',\n",
              " 'recency_days']"
            ]
          },
          "metadata": {},
          "execution_count": 13
        }
      ],
      "source": [
        "[\n",
        "'tenure_months',\n",
        "'age',\n",
        "'add_on_count',\n",
        "'monthly_recharge_inr',\n",
        "'hours_watched_per_week',\n",
        "'hd_hours_per_week',\n",
        "'sports_hours_per_week',\n",
        "'channels_watched',\n",
        "'support_calls_90d',\n",
        "'n_success_6m',\n",
        "'n_failed_6m',\n",
        "'recency_days'\n",
        "]"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "[\n",
        "'city',\n",
        "'plan_id',\n",
        "'payment_mode',\n",
        "'auto_renew'\n",
        "]"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "3oiK6P3z40N8",
        "outputId": "06a5aea0-0558-41e0-a988-5da2a839d204"
      },
      "execution_count": 14,
      "outputs": [
        {
          "output_type": "execute_result",
          "data": {
            "text/plain": [
              "['city', 'plan_id', 'payment_mode', 'auto_renew']"
            ]
          },
          "metadata": {},
          "execution_count": 14
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "y = subscribers['churned']"
      ],
      "metadata": {
        "id": "XviLkZzX5Cn4"
      },
      "execution_count": 15,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "from sklearn.model_selection import train_test_split"
      ],
      "metadata": {
        "id": "IVNmXWRU6_zZ"
      },
      "execution_count": 18,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "\n",
        "from sklearn.model_selection import (\n",
        "    train_test_split,\n",
        "    GridSearchCV,\n",
        "    StratifiedKFold\n",
        ")\n",
        "\n",
        "from sklearn.pipeline import Pipeline\n",
        "\n",
        "from sklearn.compose import ColumnTransformer\n",
        "\n",
        "from sklearn.impute import SimpleImputer\n",
        "\n",
        "from sklearn.preprocessing import (\n",
        "    StandardScaler,\n",
        "    OneHotEncoder\n",
        ")\n",
        "\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "from sklearn.metrics import (\n",
        "    accuracy_score,\n",
        "    precision_score,\n",
        "    recall_score,\n",
        "    f1_score,\n",
        "    confusion_matrix\n",
        ")\n",
        "\n",
        "import joblib"
      ],
      "metadata": {
        "id": "oCyMnB-_5FeZ"
      },
      "execution_count": 21,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "print(\"subscribers exists:\", 'subscribers' in globals())\n",
        "print(\"model_df exists:\", 'model_df' in globals())"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "Kl2GtR_r7h4d",
        "outputId": "70dbce12-2901-46a1-9d3a-813c282e4fed"
      },
      "execution_count": 23,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "subscribers exists: True\n",
            "model_df exists: False\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "numeric_features = [\n",
        "    'tenure_months',\n",
        "    'age',\n",
        "    'add_on_count',\n",
        "    'monthly_recharge_inr',\n",
        "    'hours_watched_per_week',\n",
        "    'hd_hours_per_week',\n",
        "    'sports_hours_per_week',\n",
        "    'channels_watched',\n",
        "    'support_calls_90d',\n",
        "    'n_success_6m',\n",
        "    'n_failed_6m',\n",
        "    'recency_days'\n",
        "]\n",
        "\n",
        "categorical_features = [\n",
        "    'city',\n",
        "    'plan_id',\n",
        "    'payment_mode',\n",
        "    'auto_renew'\n",
        "]"
      ],
      "metadata": {
        "id": "Hp7BWtGq7nhk"
      },
      "execution_count": 26,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "import pandas as pd\n",
        "\n",
        "subscribers = pd.read_csv(\n",
        "    \"/content/data/clean/subscribers.csv\"\n",
        ")\n",
        "\n",
        "print(subscribers.columns.tolist())\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "ZzEfC3NT7Uyt",
        "outputId": "f87b9972-413b-4f9f-f95e-2332d0a3b360"
      },
      "execution_count": 29,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "['subscriber_id', 'city', 'plan_id', 'tenure_months', 'age', 'payment_mode', 'auto_renew', 'add_on_count', 'monthly_recharge_inr', 'hours_watched_per_week', 'hd_hours_per_week', 'sports_hours_per_week', 'channels_watched', 'support_calls_90d', 'closure_request_logged', 'next_cycle_recharge_inr', 'churned']\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "recharges = pd.read_csv(\n",
        "    \"/content/data/clean/recharges.csv\"\n",
        ")\n",
        "\n",
        "print(recharges.columns.tolist())"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "u4JTXySn9f2F",
        "outputId": "8619db2b-626d-4697-b923-1768dcab0539"
      },
      "execution_count": 30,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "['recharge_id', 'subscriber_id', 'recharge_date', 'amount_inr', 'status', 'channel']\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "import json\n",
        "from pathlib import Path\n",
        "import joblib\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.compose import ColumnTransformer\n",
        "from sklearn.dummy import DummyClassifier\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "from sklearn.impute import SimpleImputer\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.metrics import (\n",
        "    accuracy_score,\n",
        "    confusion_matrix,\n",
        "    f1_score,\n",
        "    precision_score,\n",
        "    recall_score,\n",
        ")\n",
        "from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
        "\n",
        "# Paths\n",
        "SUBS_PATH = Path(\"/content/data/clean/subscribers.csv\")\n",
        "RECHARGES_PATH = Path(\"/content/data/clean/recharges.csv\")\n",
        "MODELS_DIR = Path(\"models\")\n",
        "CLEAN_DIR = Path(\"data/clean\")\n",
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n",
        "CLEAN_DIR.mkdir(parents=True, exist_ok=True)\n",
        "\n",
        "AS_OF_DATE = pd.Timestamp(\"2026-03-31\")\n",
        "COST_FN = 1200  # Missed churner\n",
        "COST_FP = 300   # Needless retention offer\n",
        "\n",
        "\n",
        "def build_feature_table(subs: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:\n",
        "    rec = recharges.copy()\n",
        "    rec[\"recharge_date\"] = pd.to_datetime(rec[\"recharge_date\"])\n",
        "    rec = rec[rec[\"recharge_date\"] <= AS_OF_DATE]\n",
        "\n",
        "    # Counts as of 2026-03-31\n",
        "    succ = rec[rec[\"status\"] == \"success\"]\n",
        "    fail = rec[rec[\"status\"] == \"failed\"]\n",
        "\n",
        "    n_succ = succ.groupby(\"subscriber_id\").size().rename(\"n_success_6m\")\n",
        "    n_fail = fail.groupby(\"subscriber_id\").size().rename(\"n_failed_6m\")\n",
        "    last_succ = succ.groupby(\"subscriber_id\")[\"recharge_date\"].max()\n",
        "    recency = (AS_OF_DATE - last_succ).dt.days.rename(\"recency_days\")\n",
        "\n",
        "    df = subs.merge(n_succ, on=\"subscriber_id\", how=\"left\")\n",
        "    df = df.merge(n_fail, on=\"subscriber_id\", how=\"left\")\n",
        "    df = df.merge(recency, on=\"subscriber_id\", how=\"left\")\n",
        "\n",
        "    df[\"n_success_6m\"] = df[\"n_success_6m\"].fillna(0).astype(int)\n",
        "    df[\"n_failed_6m\"] = df[\"n_failed_6m\"].fillna(0).astype(int)\n",
        "    # recency_days stays NaN where there is no successful recharge\n",
        "    return df\n",
        "\n",
        "\n",
        "def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:\n",
        "    num_pipe = Pipeline([\n",
        "        (\"imputer\", SimpleImputer(strategy=\"median\")),\n",
        "        (\"scaler\", StandardScaler()),\n",
        "    ])\n",
        "    cat_pipe = Pipeline([\n",
        "        (\"imputer\", SimpleImputer(strategy=\"most_frequent\")),\n",
        "        (\"ohe\", OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False)),\n",
        "    ])\n",
        "    return ColumnTransformer([\n",
        "        (\"num\", num_pipe, num_cols),\n",
        "        (\"cat\", cat_pipe, cat_cols),\n",
        "    ])\n",
        "\n",
        "\n",
        "def compute_cost(y_true: np.ndarray, y_pred: np.ndarray) -> int:\n",
        "    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()\n",
        "    return int(COST_FN * fn + COST_FP * fp)\n",
        "\n",
        "\n",
        "def evaluate_at_threshold(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:\n",
        "    preds = (probs >= thresh).astype(int)\n",
        "    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()\n",
        "    return {\n",
        "        \"threshold\": round(float(thresh), 2),\n",
        "        \"tn\": int(tn),\n",
        "        \"fp\": int(fp),\n",
        "        \"fn\": int(fn),\n",
        "        \"tp\": int(tp),\n",
        "        \"precision\": round(float(precision_score(y_true, preds, zero_division=0)), 3),\n",
        "        \"recall\": round(float(recall_score(y_true, preds, zero_division=0)), 3),\n",
        "        \"f1\": round(float(f1_score(y_true, preds, zero_division=0)), 3),\n",
        "        \"cost\": int(COST_FN * fn + COST_FP * fp),\n",
        "    }\n",
        "\n",
        "\n",
        "def main():\n",
        "    subs = pd.read_csv(SUBS_PATH)\n",
        "    recharges = pd.read_csv(RECHARGES_PATH)\n",
        "\n",
        "    # ==========================================================================\n",
        "    # TASK 1 & 2: FEATURE ENGINEERING, SPLIT & LEAKAGE EXPERIMENT\n",
        "    # ==========================================================================\n",
        "    df = build_feature_table(subs, recharges)\n",
        "    churn_total = int(df[\"churned\"].sum())\n",
        "    print(f\"Class balance: {churn_total} of {len(df)} ({churn_total / len(df) * 100:.2f}%)\")\n",
        "    print(f\"Missing recency_days count: {df['recency_days'].isna().sum()}\")\n",
        "\n",
        "    num_features = [\n",
        "        \"tenure_months\", \"age\", \"add_on_count\", \"monthly_recharge_inr\",\n",
        "        \"hours_watched_per_week\", \"hd_hours_per_week\", \"sports_hours_per_week\",\n",
        "        \"channels_watched\", \"support_calls_90d\", \"n_success_6m\",\n",
        "        \"n_failed_6m\", \"recency_days\",\n",
        "    ]\n",
        "    cat_features = [\"city\", \"plan_id\", \"payment_mode\", \"auto_renew\"]\n",
        "    leaky_num = [\"next_cycle_recharge_inr\"]\n",
        "    leaky_cat = [\"closure_request_logged\"]\n",
        "\n",
        "    y = df[\"churned\"].values\n",
        "    # 3-way split: 20% test, then 25% of remaining 80% (=20% total) val, leaving 60% train\n",
        "    df_temp, df_test, y_temp, y_test = train_test_split(\n",
        "        df, y, test_size=0.20, stratify=y, random_state=42\n",
        "    )\n",
        "    df_train, df_val, y_train, y_val = train_test_split(\n",
        "        df_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42\n",
        "    )\n",
        "    print(f\"Split sizes: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}\")\n",
        "    print(f\"Churners per split: Train={y_train.sum()}, Val={y_val.sum()}, Test={y_test.sum()}\")\n",
        "\n",
        "    # Leakage experiment\n",
        "    leaky_pipe = Pipeline([\n",
        "        (\"prep\", make_preprocessor(num_features + leaky_num, cat_features + leaky_cat)),\n",
        "        (\"clf\", RandomForestClassifier(n_estimators=100, random_state=42)),\n",
        "    ])\n",
        "    leaky_pipe.fit(df_train[num_features + leaky_num + cat_features + leaky_cat], y_train)\n",
        "    leaky_val_pred = leaky_pipe.predict(df_val[num_features + leaky_num + cat_features + leaky_cat])\n",
        "    leaky_acc = accuracy_score(y_val, leaky_val_pred)\n",
        "    leaky_f1 = f1_score(y_val, leaky_val_pred)\n",
        "\n",
        "    clean_rf_pipe = Pipeline([\n",
        "        (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "        (\"clf\", RandomForestClassifier(n_estimators=100, random_state=42)),\n",
        "    ])\n",
        "    clean_rf_pipe.fit(df_train[num_features + cat_features], y_train)\n",
        "    clean_val_pred = clean_rf_pipe.predict(df_val[num_features + cat_features])\n",
        "    clean_acc = accuracy_score(y_val, clean_val_pred)\n",
        "    clean_f1 = f1_score(y_val, clean_val_pred)\n",
        "    print(f\"Leakage Proof -> With leaky cols: Acc={leaky_acc:.3f}, F1={leaky_f1:.3f} | Without: Acc={clean_acc:.3f}, F1={clean_f1:.3f}\")\n",
        "\n",
        "    # ==========================================================================\n",
        "    # TASK 3: PREPROCESSING WITHOUT LEAKAGE\n",
        "    # ==========================================================================\n",
        "    X_train = df_train[num_features + cat_features].copy()\n",
        "    X_val = df_val[num_features + cat_features].copy()\n",
        "    X_test = df_test[num_features + cat_features].copy()\n",
        "\n",
        "    preprocessor = make_preprocessor(num_features, cat_features)\n",
        "    X_train_t = preprocessor.fit_transform(X_train)\n",
        "    X_val_t = preprocessor.transform(X_val)\n",
        "    X_test_t = preprocessor.transform(X_test)\n",
        "\n",
        "    assert not np.isnan(X_train_t).any(), \"NaNs remain in X_train_t!\"\n",
        "    assert not np.isnan(X_val_t).any(), \"NaNs remain in X_val_t!\"\n",
        "    assert not np.isnan(X_test_t).any(), \"NaNs remain in X_test_t!\"\n",
        "\n",
        "    n_out_cols = X_train_t.shape\n",
        "    learned_median_age = float(preprocessor.named_transformers_[\"num\"].named_steps[\"imputer\"].statistics_)\n",
        "    scaler_mean_tenure = float(preprocessor.named_transformers_[\"num\"].named_steps[\"scaler\"].mean_)\n",
        "    full_mean_tenure = float(df[\"tenure_months\"].mean())\n",
        "    print(f\"Preprocessed output cols: {n_out_cols} | Learned median age: {learned_median_age:.1f}\")\n",
        "    print(f\"Scaler mean tenure: {scaler_mean_tenure:.2f} vs Full-data mean tenure: {full_mean_tenure:.2f}\")\n",
        "\n",
        "    # ==========================================================================\n",
        "    # TASK 4: BASELINE, SIMPLE MODELS & OVERFITTING SWEEP\n",
        "    # ==========================================================================\n",
        "    dummy = DummyClassifier(strategy=\"most_frequent\")\n",
        "    dummy.fit(X_train, y_train)\n",
        "    dummy_pred = dummy.predict(X_val)\n",
        "    dummy_acc = accuracy_score(y_val, dummy_pred)\n",
        "    dummy_f1 = f1_score(y_val, dummy_pred, zero_division=0)\n",
        "\n",
        "    lr_base = Pipeline([\n",
        "        (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "        (\"clf\", LogisticRegression(max_iter=1000, random_state=42)),\n",
        "    ])\n",
        "    lr_base.fit(X_train, y_train)\n",
        "    lr_val_pred = lr_base.predict(X_val)\n",
        "    lr_base_metrics = {\n",
        "        \"acc\": accuracy_score(y_val, lr_val_pred),\n",
        "        \"prec\": precision_score(y_val, lr_val_pred),\n",
        "        \"rec\": recall_score(y_val, lr_val_pred),\n",
        "        \"f1\": f1_score(y_val, lr_val_pred),\n",
        "    }\n",
        "\n",
        "    dt_unres = Pipeline([\n",
        "        (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "        (\"clf\", DecisionTreeClassifier(random_state=42)),\n",
        "    ])\n",
        "    dt_unres.fit(X_train, y_train)\n",
        "    dt_train_acc = accuracy_score(y_train, dt_unres.predict(X_train))\n",
        "    dt_val_f1 = f1_score(y_val, dt_unres.predict(X_val))\n",
        "\n",
        "    rf_train_acc = accuracy_score(y_train, clean_rf_pipe.predict(X_train))\n",
        "    rf_val_f1 = clean_f1\n",
        "\n",
        "    print(f\"\\nBaseline (Most Frequent): Val Acc={dummy_acc:.3f}, Val F1={dummy_f1:.3f}\")\n",
        "    print(f\"LogisticRegression(1000): Val Acc={lr_base_metrics['acc']:.3f}, Prec={lr_base_metrics['prec']:.3f}, Rec={lr_base_metrics['rec']:.3f}, F1={lr_base_metrics['f1']:.3f}\")\n",
        "    print(f\"Unrestricted DT: Train Acc={dt_train_acc:.3f}, Val F1={dt_val_f1:.3f}\")\n",
        "    print(f\"Default RF:      Train Acc={rf_train_acc:.3f}, Val F1={rf_val_f1:.3f}\")\n",
        "\n",
        "    depth_rows = []\n",
        "    for d in range(1, 11):\n",
        "        dt_d = Pipeline([\n",
        "            (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "            (\"clf\", DecisionTreeClassifier(max_depth=d, random_state=42)),\n",
        "        ])\n",
        "        dt_d.fit(X_train, y_train)\n",
        "        tr_a = accuracy_score(y_train, dt_d.predict(X_train))\n",
        "        va_f = f1_score(y_val, dt_d.predict(X_val))\n",
        "        depth_rows.append({\"max_depth\": d, \"train_accuracy\": round(tr_a, 3), \"val_churn_f1\": round(va_f, 3)})\n",
        "    depth_df = pd.DataFrame(depth_rows)\n",
        "    print(\"\\nDecision Tree Depth Sweep:\\n\" + depth_df.to_string(index=False))\n",
        "\n",
        "    # ==========================================================================\n",
        "    # TASK 5: TUNE WITH CROSS-VALIDATION\n",
        "    # ==========================================================================\n"
      ],
      "metadata": {
        "id": "ucrFA13X9okw"
      },
      "execution_count": 35,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "from pathlib import Path\n",
        "import joblib\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.compose import ColumnTransformer\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "from sklearn.impute import SimpleImputer\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.metrics import confusion_matrix\n",
        "from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n",
        "\n",
        "# Input & Output paths\n",
        "SUBS_PATH = Path(\"data/clean/subscribers.csv\")\n",
        "RECHARGES_PATH = Path(\"data/clean/recharges.csv\")\n",
        "OUTPUTS_DIR = Path(\"outputs\")\n",
        "OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)\n",
        "\n",
        "MODEL_OUT_PATH = OUTPUTS_DIR / \"churn_model.joblib\"\n",
        "SCORES_OUT_PATH = OUTPUTS_DIR / \"test_scores.csv\"\n",
        "\n",
        "AS_OF_DATE = pd.Timestamp(\"2026-03-31\")\n",
        "COST_FN = 1200\n",
        "COST_FP = 300\n",
        "\n",
        "\n",
        "def build_feature_table(subs: pd.DataFrame, recharges: pd.DataFrame) -> pd.DataFrame:\n",
        "    rec = recharges.copy()\n",
        "    rec[\"recharge_date\"] = pd.to_datetime(rec[\"recharge_date\"])\n",
        "    rec = rec[rec[\"recharge_date\"] <= AS_OF_DATE]\n",
        "\n",
        "    succ = rec[rec[\"status\"] == \"success\"]\n",
        "    fail = rec[rec[\"status\"] == \"failed\"]\n",
        "\n",
        "    n_succ = succ.groupby(\"subscriber_id\").size().rename(\"n_success_6m\")\n",
        "    n_fail = fail.groupby(\"subscriber_id\").size().rename(\"n_failed_6m\")\n",
        "    last_succ = succ.groupby(\"subscriber_id\")[\"recharge_date\"].max()\n",
        "    recency = (AS_OF_DATE - last_succ).dt.days.rename(\"recency_days\")\n",
        "\n",
        "    df = subs.merge(n_succ, on=\"subscriber_id\", how=\"left\")\n",
        "    df = df.merge(n_fail, on=\"subscriber_id\", how=\"left\")\n",
        "    df = df.merge(recency, on=\"subscriber_id\", how=\"left\")\n",
        "\n",
        "    df[\"n_success_6m\"] = df[\"n_success_6m\"].fillna(0).astype(int)\n",
        "    df[\"n_failed_6m\"] = df[\"n_failed_6m\"].fillna(0).astype(int)\n",
        "    return df\n",
        "\n",
        "\n",
        "def make_preprocessor(num_cols: list, cat_cols: list) -> ColumnTransformer:\n",
        "    num_pipe = Pipeline([\n",
        "        (\"imputer\", SimpleImputer(strategy=\"median\")),\n",
        "        (\"scaler\", StandardScaler()),\n",
        "    ])\n",
        "    cat_pipe = Pipeline([\n",
        "        (\"imputer\", SimpleImputer(strategy=\"most_frequent\")),\n",
        "        (\"ohe\", OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False)),\n",
        "    ])\n",
        "    return ColumnTransformer([\n",
        "        (\"num\", num_pipe, num_cols),\n",
        "        (\"cat\", cat_pipe, cat_cols),\n",
        "    ])\n",
        "\n",
        "\n",
        "def val_cost(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> int:\n",
        "    preds = (probs >= thresh).astype(int)\n",
        "    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()\n",
        "    return int(COST_FN * fn + COST_FP * fp)\n",
        "\n",
        "\n",
        "def main():\n",
        "    subs = pd.read_csv(SUBS_PATH)\n",
        "    recharges = pd.read_csv(RECHARGES_PATH)\n",
        "    df = build_feature_table(subs, recharges)\n",
        "\n",
        "    num_features = list((\n",
        "        \"tenure_months\", \"age\", \"add_on_count\", \"monthly_recharge_inr\",\n",
        "        \"hours_watched_per_week\", \"hd_hours_per_week\", \"sports_hours_per_week\",\n",
        "        \"channels_watched\", \"support_calls_90d\", \"n_success_6m\",\n",
        "        \"n_failed_6m\", \"recency_days\",\n",
        "    ))\n",
        "    cat_features = list((\"city\", \"plan_id\", \"payment_mode\", \"auto_renew\"))\n",
        "    feature_cols = num_features + cat_features\n",
        "\n",
        "    y = df[\"churned\"].values\n",
        "    df_temp, df_test, y_temp, y_test = train_test_split(\n",
        "        df, y, test_size=0.20, stratify=y, random_state=42\n",
        "    )\n",
        "    df_train, df_val, y_train, y_val = train_test_split(\n",
        "        df_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42\n",
        "    )\n",
        "\n",
        "    X_train = df_train.loc[:, feature_cols]\n",
        "    X_val = df_val.loc[:, feature_cols]\n",
        "    X_test = df_test.loc[:, feature_cols]\n",
        "\n",
        "    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
        "\n",
        "    # Tune Logistic Regression\n",
        "    lr_grid = GridSearchCV(\n",
        "        Pipeline([\n",
        "            (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "            (\"clf\", LogisticRegression(max_iter=1000, random_state=42)),\n",
        "        ]),\n",
        "        param_grid={\"clf__C\": list((0.01, 0.1, 1, 10, 100))},\n",
        "        scoring=\"f1\",\n",
        "        cv=cv,\n",
        "        n_jobs=-1,\n",
        "    )\n",
        "    lr_grid.fit(X_train, y_train)\n",
        "\n",
        "    # Tune Random Forest\n",
        "    rf_grid = GridSearchCV(\n",
        "        Pipeline([\n",
        "            (\"prep\", make_preprocessor(num_features, cat_features)),\n",
        "            (\"clf\", RandomForestClassifier(random_state=42)),\n",
        "        ]),\n",
        "        param_grid={\n",
        "            \"clf__n_estimators\": list((50, 100, 150)),\n",
        "            \"clf__max_depth\": list((3, 4, 5, 6, 8)),\n",
        "            \"clf__max_features\": list((3, 4, 5)),\n",
        "        },\n",
        "        scoring=\"f1\",\n",
        "        cv=cv,\n",
        "        n_jobs=-1,\n",
        "    )\n",
        "    rf_grid.fit(X_train, y_train)\n",
        "\n",
        "    # Find cheapest threshold on validation set\n",
        "    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)\n",
        "    val_probs_lr = lr_grid.best_estimator_.predict_proba(X_val)[:, 1]\n",
        "    val_probs_rf = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]\n",
        "\n",
        "    best_lr_t = min(thresholds, key=lambda t: val_cost(y_val, val_probs_lr, t))\n",
        "    best_rf_t = min(thresholds, key=lambda t: val_cost(y_val, val_probs_rf, t))\n",
        "\n",
        "    best_lr_cost = val_cost(y_val, val_probs_lr, best_lr_t)\n",
        "    best_rf_cost = val_cost(y_val, val_probs_rf, best_rf_t)\n",
        "\n",
        "    # Select model with lowest validation cost\n",
        "    if best_rf_cost <= best_lr_cost:\n",
        "        selected_model = rf_grid.best_estimator_\n",
        "        selected_name = \"RandomForestClassifier\"\n",
        "        selected_thresh = float(best_rf_t)\n",
        "    else:\n",
        "        selected_model = lr_grid.best_estimator_\n",
        "        selected_name = \"LogisticRegression\"\n",
        "        selected_thresh = float(best_lr_t)\n",
        "\n",
        "    # 1. Persist selected pipeline to outputs/churn_model.joblib\n",
        "    joblib.dump(selected_model, MODEL_OUT_PATH)\n",
        "\n",
        "    # 2. Score test set and save to outputs/test_scores.csv\n",
        "    test_probs = selected_model.predict_proba(X_test)[:, 1]\n",
        "    test_preds = (test_probs >= selected_thresh).astype(int)\n",
        "\n",
        "    out_cols = list((\n",
        "        \"subscriber_id\",\n",
        "        \"city\",\n",
        "        \"plan_id\",\n",
        "        \"tenure_months\",\n",
        "        \"monthly_recharge_inr\",\n",
        "        \"support_calls_90d\",\n",
        "        \"n_failed_6m\",\n",
        "        \"recency_days\",\n",
        "        \"churned\",\n",
        "    ))\n",
        "    scores_df = df_test.loc[:, out_cols].copy()\n",
        "    scores_df[\"churn_prob\"] = np.round(test_probs, 6)\n",
        "    scores_df[\"threshold\"] = selected_thresh\n",
        "    scores_df[\"predicted_churn\"] = test_preds\n",
        "    scores_df.to_csv(SCORES_OUT_PATH, index=False)\n",
        "\n",
        "    print(f\"Selected Model: {selected_name} (Validation Cost: INR {min(best_rf_cost, best_lr_cost):,}, Threshold: {selected_thresh:.2f})\")\n",
        "    print(f\"Saved model to:  {MODEL_OUT_PATH.resolve()}\")\n",
        "    print(f\"Saved scores to: {SCORES_OUT_PATH.resolve()} ({len(scores_df)} rows)\")\n",
        "\n",
        "\n",
        "if __name__ == \"__main__\":\n",
        "    main()\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "DTJ1oC3n-uIW",
        "outputId": "aa1282e7-b321-4826-8804-5c6f0a7d1b14"
      },
      "execution_count": 39,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Selected Model: RandomForestClassifier (Validation Cost: INR 53,100, Threshold: 0.30)\n",
            "Saved model to:  /content/outputs/churn_model.joblib\n",
            "Saved scores to: /content/outputs/test_scores.csv (480 rows)\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [],
      "metadata": {
        "id": "5NoV6tO-AUJF"
      },
      "execution_count": null,
      "outputs": []
    }
  ]
}