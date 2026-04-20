def predict_from_counts(counts):

    class_0 = 0
    class_1 = 0

    for bitstring, freq in counts.items():

        ones = bitstring.count('1')

        if ones % 2 == 0:
            class_0 += freq
        else:
            class_1 += freq

    total = class_0 + class_1

    prob_ckd = class_1 / total

    prediction = 1 if prob_ckd > 0.5 else 0

    return prediction, prob_ckd

def get_probability_from_counts(counts):

    class_0 = 0
    class_1 = 0

    for bitstring, freq in counts.items():

        ones = bitstring.count('1')

        if ones % 2 == 0:
            class_0 += freq
        else:
            class_1 += freq

    total = class_0 + class_1

    prob_ckd = class_1 / total

    return prob_ckd

