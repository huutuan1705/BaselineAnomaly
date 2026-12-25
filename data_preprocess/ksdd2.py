from dataset import KSDD2_ROOT, KSDD2_CLS_NAMES
from data_preprocess.rsdd import RSDDSolver  # same <cls>/{train,test,ground_truth}/<specie>/ layout


if __name__ == '__main__':
    RSDDSolver(root=KSDD2_ROOT, clsnames=KSDD2_CLS_NAMES).run()
