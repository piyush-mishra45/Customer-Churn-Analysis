// Power Query (M) script - paste into Home > Transform data > New Source > Blank Query > Advanced Editor.
// Edit the folder path in `SourcePath` so it points to your copy of the project.
let
    SourcePath = "C:\Customer-Churn-Analysis\powerbi\data\customer_churn.csv",
    Source = Csv.Document(File.Contents(SourcePath), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"customerID", type text}, {"gender", type text}, {"SeniorCitizen", Int64.Type},
        {"Partner", type text}, {"Dependents", type text}, {"tenure", Int64.Type},
        {"PhoneService", type text}, {"MultipleLines", type text}, {"InternetService", type text},
        {"OnlineSecurity", type text}, {"OnlineBackup", type text}, {"DeviceProtection", type text},
        {"TechSupport", type text}, {"StreamingTV", type text}, {"StreamingMovies", type text},
        {"Contract", type text}, {"PaperlessBilling", type text}, {"PaymentMethod", type text},
        {"MonthlyCharges", type number}, {"TotalCharges", type number}, {"Churn", type text},
        {"ChurnFlag", Int64.Type}, {"TenureGroup", type text}, {"MonthlyChargesBand", type text},
        {"SeniorCitizenLabel", type text}, {"CustomerSegment", type text},
        {"ChurnProbability", type number}, {"RiskLevel", type text},
        {"PredictedChurn", type text}, {"ScoreSource", type text}
    }, "en-US")
in
    Typed
