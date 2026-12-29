# Makefile для TensorAeroSpace
# Использование: make <команда>

.PHONY: help install test jupyter_example_test lint quality-gate format security dependency-audit docs clean build package-gate publish mkdocs-serve mkdocs-build mkdocs-clean version-check version-sync

# Цвета для вывода
BLUE := \033[36m
GREEN := \033[32m
YELLOW := \033[33m
RED := \033[31m
RESET := \033[0m

# Укажите файлы, которые нужно протестировать
NOTEBOOK_FILES = example/environments/example-env-LinearLongitudinalB747.ipynb example/environments/example-env-LinearLongitudinalF16.ipynb

help: ## Показать справку по командам
	@echo "$(BLUE)TensorAeroSpace - Команды разработки$(RESET)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-25s$(RESET) %s\n", $$1, $$2}'

# === УСТАНОВКА И НАСТРОЙКА ===
install: ## Установить зависимости
	@echo "$(BLUE)Установка зависимостей...$(RESET)"
	poetry config virtualenvs.in-project true
	poetry install --with dev,test

install_dev: ## Установить dev зависимости (legacy)
	poetry config virtualenvs.in-project true
	poetry install

install-ci: ## Установить зависимости для CI
	@echo "$(BLUE)Установка зависимостей для CI...$(RESET)"
	poetry config virtualenvs.in-project true
	poetry install --with dev,test --no-interaction

# === ТЕСТИРОВАНИЕ ===
test: ## Запустить все тесты
	@echo "$(BLUE)Запуск всех тестов...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -p pytest_cov tests/ -v \
		--cov-config=pyproject.toml \
		--cov=tensoraerospace --cov-report=html:/tmp/tensoraerospace-coverage/htmlcov --cov-report=term

test-quick: ## Запустить быстрые тесты
	@echo "$(BLUE)Запуск быстрых тестов...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest tests/envs/ -x --maxfail=3 -q

run_env_test: ## Тестировать окружения (legacy)
	@echo "Running enviroments tests..."
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -s tests/envs

run_signal_test: ## Тестировать сигналы (legacy)
	@echo "Running signals tests..."
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -s tests/signals

run_bench_test: ## Тестировать бенчмарки (legacy)
	@echo "Running bench tests..."
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest -s tests/bench

test-agents: ## Тестировать агентов
	@echo "$(BLUE)Тестирование агентов...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest tests/agents/ -v

test-envs: ## Тестировать окружения
	@echo "$(BLUE)Тестирование окружений...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest tests/envs/ -v

test-signals: ## Тестировать сигналы
	@echo "$(BLUE)Тестирование сигналов...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest tests/signals/ -v

test-bench: ## Тестировать бенчмарки
	@echo "$(BLUE)Тестирование бенчмарков...$(RESET)"
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 poetry run pytest tests/bench/ -v

jupyter_example_test: ## Тестировать Jupyter примеры
	@echo "Starting tests for Jupyter Notebook files..."
	@out=$$(mktemp -d) || exit 1; \
	trap 'rm -rf "$$out"' EXIT; \
	for nb_file in $(NOTEBOOK_FILES); do \
		echo "Testing $$nb_file..."; \
		MPLBACKEND=Agg poetry run jupyter nbconvert --to notebook --execute --output-dir "$$out" "$$nb_file" --ExecutePreprocessor.timeout=600; \
		if [ $$? -ne 0 ]; then \
			echo "Test failed for $$nb_file"; \
			exit 1; \
		fi; \
	done
	@echo "All tests passed successfully!"

# === КАЧЕСТВО КОДА ===
lint: ## Проверить код линтерами
	@echo "$(BLUE)Проверка кода...$(RESET)"
	poetry run flake8 tensoraerospace --count --select=E9,F63,F7,F82 --show-source --statistics
	poetry run python scripts/ci_quality_gate.py flake8 ruff mypy

quality-gate: version-check lint security dependency-audit ## Запустить локальные CI quality/security gates

format: ## Форматировать код
	@echo "$(BLUE)Форматирование кода...$(RESET)"
	poetry run black tensoraerospace tests example
	poetry run isort tensoraerospace tests example --profile=black

fmt: ## Форматировать код (legacy)
	poetry run ruff check --fix tensoraerospace --select I

clean_code: ## Очистить код (legacy)
	poetry run ruff check --fix tensoraerospace

format-check: ## Проверить форматирование без изменений
	@echo "$(BLUE)Проверка форматирования...$(RESET)"
	poetry run black --check tensoraerospace tests example
	poetry run isort --check-only tensoraerospace tests example --profile=black

# === БЕЗОПАСНОСТЬ ===
security: ## Проверить безопасность
	@echo "$(BLUE)Проверка безопасности...$(RESET)"
	poetry run python scripts/ci_quality_gate.py bandit

dependency-audit: ## Проверить зависимости через pip-audit baseline
	poetry run python -m pip install --quiet "pip-audit>=2.10,<3"
	poetry run python scripts/dependency_audit_gate.py

# === ДОКУМЕНТАЦИЯ ===
docs: ## Сгенерировать документацию
	@echo "$(BLUE)Генерация документации...$(RESET)"
	poetry run docstr-coverage tensoraerospace --skip-magic --skip-init --skip-file-doc --fail-under=90
	poetry run mkdocs build

build_docs: ## Собрать документацию (MkDocs)
	poetry run mkdocs build

check_doc_quality: ## Проверить качество документации (legacy)
	poetry run docstr-coverage ./tensoraerospace --skip-magic --skip-init --skip-file-doc  --fail-under=90.0

docs-serve: ## Запустить сервер документации (MkDocs)
	@echo "$(BLUE)MkDocs: serve http://127.0.0.1:8000$(RESET)"
	poetry run mkdocs serve

mkdocs-serve: ## Запустить MkDocs сервер (docs_new)
	@echo "$(BLUE)MkDocs: serve http://127.0.0.1:8000$(RESET)"
	poetry run mkdocs serve

mkdocs-build: ## Собрать MkDocs сайт (docs_new/site)
	@echo "$(BLUE)MkDocs: build$(RESET)"
	poetry run mkdocs build

mkdocs-clean: ## Очистить MkDocs сборку
	@echo "$(BLUE)MkDocs: clean$(RESET)"
	rm -rf site

# === СБОРКА И ПУБЛИКАЦИЯ ===
clean: ## Очистить временные файлы
	@echo "$(BLUE)Очистка...$(RESET)"
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/

build: ## Собрать пакет
	@echo "$(BLUE)Сборка пакета...$(RESET)"
	poetry build

package-gate: build ## Проверить собранный пакет перед публикацией
	poetry run twine check dist/*
	poetry run python scripts/package_gate.py

publish-test: ## Опубликовать в TestPyPI
	@echo "$(BLUE)Публикация в TestPyPI...$(RESET)"
	poetry config repositories.testpypi https://test.pypi.org/legacy/
	poetry publish -r testpypi

publish: ## Опубликовать в PyPI
	@echo "$(YELLOW)Публикация в PyPI...$(RESET)"
	@echo "$(RED)Внимание! Это опубликует пакет в продакшн!$(RESET)"
	@read -p "Продолжить? [y/N] " confirm && [ "$$confirm" = "y" ]
	poetry publish

# === DOCKER ===
docker_build: ## Собрать Docker образ
	docker build -t tensoraerospace:local . --platform=linux/amd64

docker_debug: ## Запустить Docker в debug режиме
	docker run --rm -it -p 8888:8888 -v ${PWD}/projects:/workspace/projects tensoraerospace:local

# === КОМПЛЕКСНЫЕ КОМАНДЫ ===
check-all: version-check format-check lint security test docs ## Полная проверка кода

ci-test: install-ci version-check test lint security docs ## CI pipeline тестирование

dev-setup: install ## Настройка среды разработки
	@echo "$(GREEN)Среда разработки настроена!$(RESET)"
	@echo "$(BLUE)Доступные команды:$(RESET)"
	@make help

# === ВЕРСИОНИРОВАНИЕ ===
version: ## Показать версию
	@poetry version

version-check: ## Проверить версию pyproject.toml против последнего stable git tag
	poetry run python scripts/version_gate.py --check-latest-tag

version-sync: ## Синхронизировать версию pyproject.toml с последним stable git tag
	poetry run python scripts/version_gate.py --sync-latest-tag

bump-patch: ## Увеличить patch версию
	@poetry version patch
	@echo "$(GREEN)Версия обновлена до: $(shell poetry version -s)$(RESET)"

bump-minor: ## Увеличить minor версию
	@poetry version minor
	@echo "$(GREEN)Версия обновлена до: $(shell poetry version -s)$(RESET)"

bump-major: ## Увеличить major версию
	@poetry version major
	@echo "$(GREEN)Версия обновлена до: $(shell poetry version -s)$(RESET)"

# === АЛИАСЫ ===
t: test ## Алиас для test
f: format ## Алиас для format
l: lint ## Алиас для lint
c: clean ## Алиас для clean
b: build ## Алиас для build
