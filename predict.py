import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

try:
    ensemble = joblib.load('models/bbbp_ensemble_model.pkl')
except:
    print("Ошибка: Файл bbbp_ensemble_model.pkl не найден!")


def extract_features_safe(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return np.append(np.array(fp), [mw, logp])

def predict_my_molecule(name, smiles):
    feature = extract_features_safe(smiles)

    if feature is None:
        return "Ошибка: Некорректный SMILES-код молекулы!"

    features_array = np.array([feature])

    prediction = ensemble.predict(features_array)[0]
    probability = ensemble.predict_proba(features_array)[0]
    prob_class_1 = probability[1]

    results = 'проникает в мозг' if prediction == 1 else 'Не проникает в мозг'
    print(f"Молекула: {smiles}")
    print(f"Вердикт модели: {name} {results}")
    print(f"Уверенность модели (вероятность): {prob_class_1 * 100:.2f}%\n")