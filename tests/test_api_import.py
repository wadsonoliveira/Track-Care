def test_api_import():
    from trackcare.api import create_app
    app = create_app()
    assert app is not None
