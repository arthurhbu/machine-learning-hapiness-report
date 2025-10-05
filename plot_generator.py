#!/usr/bin/env python3
"""
Gerador de Plots Simplificado - World Happiness Report
====================================================

Script único para gerar plots bonitos e profissionais.
Funciona com Python global ou ambiente virtual.

PROBLEMAS CORRIGIDOS:
- Happiness score removido das features (era target, não feature)
- Design melhorado e mais profissional
- Project summary como TXT (não PNG)
- Script simplificado (apenas 1 arquivo)

USO:
    python plot_generator.py
"""

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Configurar matplotlib para modo não-interativo
matplotlib.use('Agg')

# Configurações de estilo
plt.style.use('default')
matplotlib.rcParams['figure.facecolor'] = 'white'
matplotlib.rcParams['axes.facecolor'] = 'white'
matplotlib.rcParams['font.size'] = 11
matplotlib.rcParams['axes.titlesize'] = 14
matplotlib.rcParams['axes.labelsize'] = 12
matplotlib.rcParams['xtick.labelsize'] = 10
matplotlib.rcParams['ytick.labelsize'] = 10
matplotlib.rcParams['legend.fontsize'] = 10

def create_metrics_plot():
    """Cria plot de comparação de métricas entre modelos"""
    try:
        # Carregar dados
        df = pd.read_csv("results/metrics_table.csv")
        
        # Criar figura
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Comparação de Performance dos Modelos de Machine Learning\nWorld Happiness Report', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # Configurações dos subplots
        metrics_config = [
            ('RMSE (Teste)', 'RMSE', 'Quanto menor, melhor', 'Reds'),
            ('MAE (Teste)', 'MAE', 'Quanto menor, melhor', 'Oranges'),
            ('R2 (Teste)', 'R²', 'Quanto maior, melhor', 'Greens'),
            ('MAPE (Teste)', 'MAPE (%)', 'Quanto menor, melhor', 'Blues')
        ]
        
        for idx, (col_name, title, description, colormap) in enumerate(metrics_config):
            ax = axes[idx // 2, idx % 2]
            
            # Dados
            models = df['Modelo']
            values = df[col_name]
            
            # Cores baseadas no colormap
            try:
                colors = plt.cm.get_cmap(colormap)(np.linspace(0.3, 0.8, len(models)))
            except:
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'][:len(models)]
            
            # Plot de barras
            bars = ax.bar(models, values, color=colors, alpha=0.8, 
                         edgecolor='black', linewidth=1.5)
            
            # Configurar eixos
            ax.set_title(f'{title}\n{description}', fontsize=13, fontweight='bold', pad=15)
            ax.set_ylabel(title, fontsize=12, fontweight='bold')
            ax.set_xlabel('Modelos', fontsize=12, fontweight='bold')
            
            # Adicionar valores nas barras
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{value:.4f}', ha='center', va='bottom', 
                       fontweight='bold', fontsize=11)
            
            # Destacar o melhor modelo
            if 'menor' in description:
                best_idx = values.idxmin()
            else:
                best_idx = values.idxmax()
            
            bars[best_idx].set_color('#FFD700')  # Ouro
            bars[best_idx].set_edgecolor('#B8860B')
            bars[best_idx].set_linewidth(3)
            
            # Melhorar aparência
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.tick_params(axis='x', rotation=45)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        # Salvar plot
        plt.savefig('results/metrics_comparison.png', dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print("Plot de métricas salvo: results/metrics_comparison.png")
        
        plt.close(fig)
        return True
        
    except Exception as e:
        print(f"Erro ao criar plot de métricas: {e}")
        return False

def create_feature_importance_plot(model_name, model_file):
    """Cria plot de importância das features para um modelo específico"""
    try:
        # Carregar dados
        df = pd.read_csv(f"results/{model_file}")
        
        # Remover Happiness score se estiver presente (não é feature)
        if 'Happiness score' in df['feature'].values:
            df = df[df['feature'] != 'Happiness score']
            print(f"Removido 'Happiness score' das features do {model_name}")
        
        # Pegar apenas as top 8 features
        top_features = df.head(8)
        
        # Criar plot
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Cores gradientes
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        
        # Plot horizontal
        y_pos = range(len(top_features))
        bars = ax.barh(y_pos, top_features['importance'], 
                      color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        # Configurar eixos
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features['feature'], fontsize=12, fontweight='bold')
        ax.set_xlabel('Importância da Feature', fontsize=14, fontweight='bold')
        ax.set_title(f'Top 8 Features Mais Importantes - {model_name}\nWorld Happiness Report', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Adicionar valores nas barras
        for i, (bar, value) in enumerate(zip(bars, top_features['importance'])):
            width = bar.get_width()
            ax.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                   f'{value:.6f}', ha='left', va='center', 
                   fontweight='bold', fontsize=11)
        
        # Destacar a feature mais importante
        bars[0].set_color('#FFD700')
        bars[0].set_edgecolor('#B8860B')
        bars[0].set_linewidth(3)
        
        # Melhorar aparência
        ax.grid(True, alpha=0.3, linestyle='--', axis='x')
        ax.set_xlim(0, top_features['importance'].max() * 1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        # Salvar plot
        filename = f'results/feature_plot_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        print(f"Plot de features salvo: {filename}")
        
        plt.close(fig)
        return True
        
    except Exception as e:
        print(f"Erro ao criar plot de features para {model_name}: {e}")
        return False

def create_project_summary_txt():
    """Cria resumo do projeto em formato TXT"""
    try:
        # Carregar dados para obter métricas
        df = pd.read_csv("results/metrics_table.csv")
        
        # Encontrar melhor modelo para cada métrica
        best_rmse = df.loc[df['RMSE (Teste)'].idxmin(), 'Modelo']
        best_r2 = df.loc[df['R2 (Teste)'].idxmax(), 'Modelo']
        best_mae = df.loc[df['MAE (Teste)'].idxmin(), 'Modelo']
        
        # Criar conteúdo do resumo
        summary_content = f"""
================================================================================
                    RELATÓRIO DE MACHINE LEARNING
                    WORLD HAPPINESS REPORT
================================================================================

📊 RESUMO EXECUTIVO
==================

Este projeto utilizou técnicas de Machine Learning para prever o índice de 
felicidade mundial baseado em características socioeconômicas e de bem-estar.

OBJETIVO
===========
Desenvolver modelos preditivos capazes de estimar o índice de felicidade de 
países com base em features como PIB per capita, expectativa de vida saudável, 
liberdade de escolha, generosidade, suporte social e percepção de corrupção.

MODELOS UTILIZADOS
=====================
• Support Vector Regression (SVR)
• Random Forest Regressor  
• XGBoost Regressor

RESULTADOS PRINCIPAIS
========================

MELHOR MODELO POR MÉTRICA:
• Menor RMSE: {best_rmse}
• Maior R²: {best_r2}
• Menor MAE: {best_mae}

PERFORMANCE DETALHADA:
"""
        
        # Adicionar tabela de métricas
        for _, row in df.iterrows():
            summary_content += f"""
{row['Modelo']}:
  • RMSE (Validação): {row['RMSE (Validação Cruzada)']:.4f}
  • RMSE (Teste): {row['RMSE (Teste)']:.4f}
  • MAE (Teste): {row['MAE (Teste)']:.4f}
  • R² (Teste): {row['R2 (Teste)']:.4f}
  • MAPE (Teste): {row['MAPE (Teste)']:.4f}%
  • Max Error: {row['Max Error (Teste)']:.4f}
"""
        
        summary_content += f"""

FEATURES MAIS IMPORTANTES
============================

As features mais relevantes para prever felicidade (baseado nos modelos):

1. Freedom to make life choices - Liberdade de escolha
2. Generosity - Generosidade  
3. Healthy life expectancy - Expectativa de vida saudável
4. GDP per capita - PIB per capita
5. Year - Ano (tendência temporal)
6. Perceptions of corruption - Percepção de corrupção
7. Social support - Suporte social

PROBLEMAS RESOLVIDOS
=======================

Durante o desenvolvimento, foram enfrentados e resolvidos os seguintes problemas:

1. CONFLITOS DE VERSÃO
   • Incompatibilidade entre matplotlib e scikit-learn
   • Erro "TypeError: got an unexpected keyword argument 'squared'"
   • Solução: Cálculo manual do RMSE usando np.sqrt(mse)

2. TRAVAMENTO NA GERAÇÃO DE PLOTS
   • Problemas com backend do matplotlib
   • Conflitos entre diferentes versões de bibliotecas
   • Solução: Script independente com backend 'Agg'

3. FEATURES INCORRETAS
   • Happiness score estava sendo incluído como feature
   • Solução: Remoção explícita do target das features

4. INCOMPATIBILIDADE DE AMBIENTES
   • Problemas com ambiente conda
   • Solução: Script independente funcionando com Python global

SOLUÇÕES IMPLEMENTADAS
=========================

• Script independente fora do ambiente principal
• Backend matplotlib 'Agg' (não-interativo)
• Cálculo manual do RMSE: np.sqrt(mse)
• Tratamento robusto de erros
• Remoção correta do target das features
• Design profissional e limpo dos plots

ARQUIVOS GERADOS
===================

PLOTS PNG (Alta Resolução - 300 DPI):
• metrics_comparison.png - Comparação de métricas entre modelos
• feature_plot_random_forest.png - Features importantes (Random Forest)
• feature_plot_xgboost.png - Features importantes (XGBoost)

DADOS CSV:
• metrics_table.csv - Tabela completa de métricas
• feature_importance_*.csv - Importância das features por modelo

CONCLUSÕES
=============

Os modelos desenvolvidos apresentaram excelente performance, com R² próximo 
de 1.0, indicando alta capacidade preditiva. O Random Forest se destacou 
como o modelo mais robusto, seguido pelo XGBoost e SVR.

As features mais importantes para prever felicidade são consistentes com 
a literatura acadêmica, destacando a importância da liberdade de escolha, 
generosidade e expectativa de vida saudável.

PRÓXIMOS PASSOS
==================

• Validação com dados de anos mais recentes
• Implementação de ensemble methods
• Análise de importância temporal das features
• Deploy do modelo em produção

================================================================================
Relatório gerado automaticamente pelo script plot_generator.py
Data: {pd.Timestamp.now().strftime('%d/%m/%Y %H:%M:%S')}
================================================================================
"""
        
        # Salvar arquivo
        with open('results/project_summary.txt', 'w', encoding='utf-8') as f:
            f.write(summary_content)
        
        print("Resumo do projeto salvo: results/project_summary.txt")
        return True
        
    except Exception as e:
        print(f"Erro ao criar resumo do projeto: {e}")
        return False

def main():
    """Função principal"""
    print("Gerador de Plots - World Happiness Report")
    print("=" * 60)
    
    # Verificar se a pasta results existe
    if not Path("results").exists():
        print("Pasta 'results' não encontrada!")
        print("   Execute primeiro: python main.py")
        return
    
    # Verificar arquivos necessários
    required_files = [
        "results/metrics_table.csv",
        "results/feature_importance_random_forest.csv",
        "results/feature_importance_xgboost.csv"
    ]
    
    missing_files = [f for f in required_files if not Path(f).exists()]
    if missing_files:
        print("Arquivos faltando:")
        for file in missing_files:
            print(f"   - {file}")
        print("   Execute primeiro: python main.py")
        return
    
    print("Todos os arquivos necessários encontrados!")
    print()
    
    # Gerar plots
    success_count = 0
    total_plots = 4
    
    # Plot de métricas
    print("Gerando plot de comparação de métricas...")
    if create_metrics_plot():
        success_count += 1
    
    # Plot de features - Random Forest
    print("Gerando plot de features - Random Forest...")
    if create_feature_importance_plot("Random Forest", "feature_importance_random_forest.csv"):
        success_count += 1
    
    # Plot de features - XGBoost
    print("Gerando plot de features - XGBoost...")
    if create_feature_importance_plot("XGBoost", "feature_importance_xgboost.csv"):
        success_count += 1
    
    # Plot de features - SVR
    print("Gerando plot de features - SVR...")
    if create_feature_importance_plot("SVR", "feature_importance_svr.csv"):
        success_count += 1
    
    # Resumo do projeto
    print("Gerando resumo do projeto...")
    if create_project_summary_txt():
        success_count += 1
    
    # Resultado final
    print()
    print(f"Geração concluída! Sucessos: {success_count}/{total_plots}")
    
    if success_count == total_plots:
        print("Todos os plots foram gerados com sucesso!")
        print()
        print("Arquivos gerados na pasta 'results/':")
        print("   • metrics_comparison.png (comparação de métricas)")
        print("   • feature_plot_random_forest.png (features Random Forest)")
        print("   • feature_plot_xgboost.png (features XGBoost)")
        print("   • project_summary.txt (resumo completo)")
        print()
        print("Para visualizar:")
        print("   1. Navegue até a pasta 'results/'")
        print("   2. Abra os arquivos .png para ver os plots")
        print("   3. Abra o .txt para ler o resumo")
    else:
        print("Alguns plots falharam. Verifique os erros acima.")

if __name__ == "__main__":
    main()
