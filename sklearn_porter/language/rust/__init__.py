from sklearn_porter.language.LanguageABC import LanguageABC


class Rust(LanguageABC):
    KEY = 'rust'
    LABEL = 'Rust'

    DEPENDENCIES = ['rustc']
    SUFFIX = 'rs'

    # rustc -C opt-level=3 tmp/estimator.rs -o tmp/estimator
    CMD_COMPILE = 'rustc -C opt-level=3 {src_path} -o {dest_path}'

    # tmp/estimator <args>
    CMD_EXECUTE = '{dest_path}'

    # yapf: disable
    TEMPLATES = {
        'init':         'let {{ name }} = {{ value }};',

        # if/else condition:
        'if':           'if {{ a }} {{ op }} {{ b }} {',
        'else':         '} else {',
        'endif':        '}',

        # Basics:
        'indent':       '    ',
        'join':         ';',
        'type':         '{{ value }}',

        # Arrays:
        'in_brackets':  '[{{ value }}]',
        'arr[]':        'const {{ name }}: [{{ type }}; {{ n }}] = [{{ values }}];',  # pylint: disable=line-too-long
        'arr[][]':      'const {{ name }}: [[{{ type }}; {{ m }}]; {{ n }}] = [{{ values }}];',  # pylint: disable=line-too-long
        'arr[][][]':    'const {{ name }}: [[[{{ type }}; {{ k }}]; {{ m }}]; {{ n }}] = [{{ values }}];',  # pylint: disable=line-too-long

        # Primitive data types:
        'int':          'i32',
        'double':       'f64'
    }
    # yapf: enable
