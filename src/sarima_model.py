import pandas as pd
import numpy as np
import logging
import pickle
from typing import Tuple, Dict, Any, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX
from config.config import SARIMAConfig

logger = logging.getLogger(__name__)

class SARIMAModel:
    def __init__(self, config: SARIMAConfig):
        self.config = config
        self.model = None
        self.results = None
        self.best_params = None
    
    def grid_search(self, train_data: pd.Series) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int], float]:
        logger.info("开始SARIMA参数网格搜索")
        
        best_aic = float('inf')
        best_params = None
        best_seasonal_params = None
        
        p_range = range(*self.config.p_range)
        d_range = range(*self.config.d_range)
        q_range = range(*self.config.q_range)
        P_range = range(*self.config.P_range)
        D_range = range(*self.config.D_range)
        Q_range = range(*self.config.Q_range)
        s = self.config.s
        
        total_iterations = len(list(p_range)) * len(list(d_range)) * len(list(q_range))
        if self.config.seasonal:
            total_iterations *= len(list(P_range)) * len(list(D_range)) * len(list(Q_range))
        
        logger.info(f"总迭代次数: {total_iterations}")
        
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    if self.config.seasonal:
                        for P in P_range:
                            for D in D_range:
                                for Q in Q_range:
                                    try:
                                        model = SARIMAX(
                                            train_data,
                                            order=(p, d, q),
                                            seasonal_order=(P, D, Q, s),
                                            enforce_stationarity=False,
                                            enforce_invertibility=False
                                        )
                                        results = model.fit(disp=False)
                                        
                                        if results.aic < best_aic:
                                            best_aic = results.aic
                                            best_params = (p, d, q)
                                            best_seasonal_params = (P, D, Q, s)
                                            logger.info(f"找到更优参数: order={best_params}, seasonal_order={best_seasonal_params}, AIC={best_aic:.2f}")
                                    except Exception as e:
                                        logger.debug(f"参数 ({p},{d},{q})x({P},{D},{Q},{s}) 失败: {str(e)}")
                    else:
                        try:
                            model = SARIMAX(
                                train_data,
                                order=(p, d, q),
                                enforce_stationarity=False,
                                enforce_invertibility=False
                            )
                            results = model.fit(disp=False)
                            
                            if results.aic < best_aic:
                                best_aic = results.aic
                                best_params = (p, d, q)
                                best_seasonal_params = (0, 0, 0, 0)
                                logger.info(f"找到更优参数: order={best_params}, AIC={best_aic:.2f}")
                        except Exception as e:
                            logger.debug(f"参数 ({p},{d},{q}) 失败: {str(e)}")
        
        logger.info(f"网格搜索完成, 最优参数: order={best_params}, seasonal_order={best_seasonal_params}, AIC={best_aic:.2f}")
        return best_params, best_seasonal_params, best_aic
    
    def train(self, train_data: pd.Series, params: Optional[Tuple[int, int, int]] = None, 
              seasonal_params: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        logger.info("开始训练SARIMA模型")
        
        if params is None or seasonal_params is None:
            params, seasonal_params, best_aic = self.grid_search(train_data)
        else:
            best_aic = None
        
        self.best_params = {
            'order': params,
            'seasonal_order': seasonal_params
        }
        
        logger.info(f"使用参数训练模型: order={params}, seasonal_order={seasonal_params}")
        
        try:
            self.model = SARIMAX(
                train_data,
                order=params,
                seasonal_order=seasonal_params if self.config.seasonal else (0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            self.results = self.model.fit(disp=False)
            
            summary = {
                'order': params,
                'seasonal_order': seasonal_params,
                'aic': self.results.aic,
                'bic': self.results.bic,
                'log_likelihood': self.results.llf,
                'params': self.results.params.to_dict()
            }
            
            logger.info(f"SARIMA模型训练完成, AIC={summary['aic']:.2f}, BIC={summary['bic']:.2f}")
            return summary
            
        except Exception as e:
            logger.error(f"SARIMA模型训练失败: {str(e)}")
            raise
    
    def predict(self, start: Optional[int] = None, end: Optional[int] = None, 
                forecast_days: Optional[int] = None) -> pd.Series:
        if self.results is None:
            raise ValueError("模型尚未训练")
        
        if forecast_days is not None:
            logger.info(f"生成未来{forecast_days}天预测")
            forecast = self.results.get_forecast(steps=forecast_days)
            return forecast.predicted_mean
        
        logger.info(f"生成预测: start={start}, end={end}")
        prediction = self.results.predict(start=start, end=end)
        return prediction
    
    def get_forecast_with_confidence(self, forecast_days: int) -> Tuple[pd.Series, pd.DataFrame]:
        if self.results is None:
            raise ValueError("模型尚未训练")
        
        logger.info(f"生成未来{forecast_days}天预测(含置信区间)")
        forecast = self.results.get_forecast(steps=forecast_days)
        mean = forecast.predicted_mean
        conf_int = forecast.conf_int()
        return mean, conf_int
    
    def get_residuals(self) -> pd.Series:
        if self.results is None:
            raise ValueError("模型尚未训练")
        return self.results.resid
    
    def ljung_box_test(self, lags: int = 20) -> Dict[str, Any]:
        if self.results is None:
            raise ValueError("模型尚未训练")
        
        from statsmodels.stats.diagnostic import acorr_ljungbox
        import numpy as np
        
        residuals = self.results.resid.dropna()
        lb_result = acorr_ljungbox(residuals, lags=lags, return_df=True)
        
        lb_stat = lb_result['lb_stat'].values
        lb_pvalue = lb_result['lb_pvalue'].values
        
        return {
            'lb_stat': lb_stat,
            'lb_pvalue': lb_pvalue,
            'lags': lags,
            'is_white_noise': np.all(lb_pvalue > 0.05)
        }
    
    def save_model(self, filepath: Optional[str] = None) -> None:
        if filepath is None:
            filepath = self.config.model_save_path
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'results': self.results,
                'best_params': self.best_params,
                'config': self.config
            }, f)
        
        logger.info(f"SARIMA模型已保存到: {filepath}")
    
    @staticmethod
    def load_model(filepath: str) -> 'SARIMAModel':
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        model = SARIMAModel(data['config'])
        model.model = data['model']
        model.results = data['results']
        model.best_params = data['best_params']
        
        logger.info(f"从 {filepath} 加载SARIMA模型")
        return model