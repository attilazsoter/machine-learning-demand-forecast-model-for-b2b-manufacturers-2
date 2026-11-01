{# Use exact custom schema names (raw_kaggle, raw_supply, staging, intermediate, marts)
   instead of dbt's default `<target>_custom` concatenation. #}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {%- if custom_schema_name is none -%}
        {{ target.schema }}
    {%- else -%}
        {{ custom_schema_name | trim }}
    {%- endif -%}
{%- endmacro %}
