from collections import OrderedDict

from sklearn_porter.language.c import C
from sklearn_porter.language.go import Go
from sklearn_porter.language.java import Java
from sklearn_porter.language.js import JavaScript
from sklearn_porter.language.php import PHP
from sklearn_porter.language.ruby import Ruby
from sklearn_porter.language.rust import Rust

LANGUAGES = OrderedDict(
    {
        C.KEY: C,
        Go.KEY: Go,
        Java.KEY: Java,
        JavaScript.KEY: JavaScript,
        PHP.KEY: PHP,
        Ruby.KEY: Ruby,
        Rust.KEY: Rust
    }
)

__all__ = ['C', 'Go', 'Java', 'JavaScript', 'PHP', 'Ruby', 'Rust', 'LANGUAGES']
