import logging
import sys
import warnings
from functools import partial

import torch
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm

warnings.filterwarnings("ignore")
sys.path.append('../pygkernels')
from pygkernels.cluster import KWard
from pygkernels.data import Datasets
from pygkernels.measure import kernels
from pygkernels.scenario import ParallelByGraphs
from pygkernels.util import load_or_calc_and_save, configure_logging

configure_logging()
logger = logging.getLogger()


def _calc_one_measure(n_params, estimator_class, measure_class, graphs, info):
    print(f'Start {measure_class}')
    classic_plot = ParallelByGraphs(adjusted_rand_score, n_params, progressbar=False, verbose=True, ignore_errors=True)
    x, y, error = classic_plot.perform(estimator_class, measure_class, graphs, info['k'], n_jobs=1)
    return measure_class.name, {
        'x': x, 'y': y, 'error': error
    }


def _calc_one_measure_with_cache(n_params, estimator_class, measure_class, graphs, info, root='./cache/datasets_kward/temp',
                                 dataset_name=""):
    @load_or_calc_and_save(f'{root}/{dataset_name}_{measure_class.name}.pkl')
    def _calc(n_graphs=None, n_params=101, n_jobs=-1):
        return _calc_one_measure(n_params, estimator_class, measure_class, graphs, info)

    return _calc(n_graphs=None, n_params=n_params, n_jobs=1)


def _calc_best_params(dataset_name, n_params, n_jobs):
    graph, info = Datasets()[dataset_name]
    print(info)
    n_gpu = torch.cuda.device_count()

    dataset_results = Parallel(n_jobs=n_jobs, backend='loky')(delayed(_calc_one_measure_with_cache)(
        n_params, partial(KWard, device=idx % n_gpu if n_gpu > 0 else 'cpu'), measure_class, [graph], info,
        dataset_name=dataset_name
    ) for idx, measure_class in enumerate(tqdm(kernels, desc=info['name'])))
    dataset_results = dict(dataset_results)

    print(f'COMPLETED {info["name"]}')
    return info['name'], dataset_results


def _dataset(dataset_name, n_params=101, n_jobs=-1, root='./cache/datasets_kward'):
    @load_or_calc_and_save(f'{root}/{dataset_name}.pkl')
    def _calc(n_graphs=None, n_params=101, n_jobs=-1):
        return _calc_best_params(dataset_name, n_params, n_jobs=n_jobs)

    return _calc(n_graphs=None, n_params=n_params, n_jobs=n_jobs)


def datasets_kward(n_params=101, n_jobs=-1):
    datasets = [
        'dolphins',
        'polbooks',
        'football',
        'karate',
        'news_2cl1',
        'news_2cl2',
        'news_2cl3',
        'news_3cl1',
        'news_3cl2',
        'news_3cl3',
        'news_5cl1',
        'news_5cl2',
        'news_5cl3',
        # 'eu-core',
    ]
    return dict([(dataset, _dataset(dataset, n_params, n_jobs)) for dataset in datasets])


if __name__ == '__main__':
    datasets_kward(n_jobs=4)
