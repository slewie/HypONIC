import numpy as np


class History:
    """
    This class is used to track the history of the optimizer. It tracks the global best, current best, and the time of
    the epoch.
    Also, it provides methods to visualize the history of the optimizer.

    """

    def __init__(self, **kwargs):
        self.optimizer = kwargs['optimizer']
        self.epoch = kwargs['epoch']
        self.population_size = kwargs['population_size']
        self._initial_best = None
        self._completed = 0
        self._stale_epochs = 0

        self.global_best_list = np.zeros((self.epoch, self.optimizer.dimensions))  # coordinates of the global best
        self.global_best_fitness_list = np.zeros(self.epoch)  # fitness of the global best
        self.current_best_list = np.zeros((self.epoch, self.optimizer.dimensions))  # coordinates of the current best
        self.current_best_fitness_list = np.zeros(self.epoch)  # fitness of the current best
        self.epoch_time_list = np.zeros(self.epoch)  # time of the current epoch

    def record_initial_best(self):
        """Snapshot this run without counting initialization as an epoch."""
        self._initial_best = self.optimizer.get_best_solution(), self.optimizer.get_best_score()

    def update_history(self, epoch, epoch_time):
        """
        This method updates the history of the optimizer
        """
        best = self.optimizer.get_best_score()
        current = self.optimizer.get_current_best_score() if self.optimizer.tracks_current_best else best
        if isinstance(best, int) or isinstance(current, int):
            self.global_best_fitness_list = self.global_best_fitness_list.astype(object, copy=False)
            self.current_best_fitness_list = self.current_best_fitness_list.astype(object, copy=False)
        previous = self.global_best_fitness_list[epoch - 1] if epoch else (
            self._initial_best[1] if self._initial_best is not None else None
        )
        self._stale_epochs = self._stale_epochs + 1 if best == previous else 0
        self.global_best_list[epoch] = self.optimizer.get_best_solution()
        self.global_best_fitness_list[epoch] = best
        if current is None:
            self.current_best_list[epoch] = np.nan
            self.current_best_fitness_list[epoch] = np.nan
        elif self.optimizer.tracks_current_best:
            self.current_best_list[epoch] = self.optimizer.get_current_best_solution()
            self.current_best_fitness_list[epoch] = current
        else:
            self.current_best_list[epoch] = self.global_best_list[epoch]
            self.current_best_fitness_list[epoch] = self.global_best_fitness_list[epoch]
        self.epoch_time_list[epoch] = epoch_time
        self._completed = epoch + 1

    def trim(self):
        """Discard unused preallocated rows after early stopping."""
        if self._completed == self.epoch:
            return
        for key, values in self.get_history().items():
            setattr(self, key, values.copy())
        self.epoch = self._completed

    def get_history(self) -> dict:
        """
        This method returns the history of the optimizer
        """
        history = {
            'global_best_list': self.global_best_list,
            'global_best_fitness_list': self.global_best_fitness_list,
            'current_best_list': self.current_best_list,
            'current_best_fitness_list': self.current_best_fitness_list,
            'epoch_time_list': self.epoch_time_list
        }
        return {key: values[:self._completed] for key, values in history.items()}

    def get_global_best(self) -> tuple:
        """
        This method returns the global best
        """
        if not self._completed:
            if self._initial_best is None:
                return None, None
            point, score = self._initial_best
            return point.copy(), score
        last = self._completed - 1
        return self.global_best_list[last].copy(), self.global_best_fitness_list[last]

    def get_current_best(self) -> tuple:
        """
        This method returns the current best
        """
        if not self._completed:
            return self.get_global_best()
        last = self._completed - 1
        score = self.current_best_fitness_list[last]
        if isinstance(score, (float, np.floating)) and np.isnan(score):
            return None, None
        return self.current_best_list[last].copy(), score

    @staticmethod
    def visualize(func):
        """
        Decorator to visualize the history of the optimizer

        :param func: function to be decorated
        """

        def wrapper(*args, **kwargs):
            try:
                import matplotlib.pyplot as plt
            except ImportError as exc:
                raise ImportError("History plots require hyponic[plot]") from exc
            plt.figure(figsize=(12, 8))
            func(*args, **kwargs)
            plt.legend()
            plt.show()

        return wrapper

    @visualize
    def visualize_fitness(self):
        """
        This method visualizes the history of the optimizer
        """
        import matplotlib.pyplot as plt

        plt.plot(self.global_best_fitness_list, label='Global Best')
        plt.plot(self.current_best_fitness_list, label='Current Best')
        plt.xlabel('Epochs')
        plt.ylabel('Fitness')
        plt.title('Fitness vs Epochs')

    @visualize
    def visualize_time(self):
        """
        This method visualizes the history of the optimizer
        """
        import matplotlib.pyplot as plt

        plt.plot(self.epoch_time_list, label='Epoch Time')
        plt.xlabel('Epochs')
        plt.ylabel('Time')
        plt.title('Time vs Epochs')

    def is_early_stopping(self, current_epoch, early_stopping: int):
        """
        This method checks if the early stopping condition is met

        :param current_epoch: current epoch
        :param early_stopping: number of epochs to wait before stopping the optimization

        :return: boolean
        """
        return early_stopping is not None and self._stale_epochs >= early_stopping
