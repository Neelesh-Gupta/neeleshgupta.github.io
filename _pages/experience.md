---
layout: page
title: Experience
permalink: /experience/
description: research and industry roles, most recent first.
nav: true
nav_order: 3
---

<style>
  .experience-entry {
    border-left: 3px solid var(--global-theme-color);
    padding-left: 1.25rem;
    margin-bottom: 2.25rem;
  }
  .experience-entry h3 {
    margin-bottom: 0.15rem;
  }
  .experience-meta {
    color: var(--global-text-color-light);
    margin-bottom: 0.5rem;
  }
  .experience-project {
    font-style: italic;
    margin-bottom: 0.5rem;
  }
  .experience-entry ul {
    margin-bottom: 0.5rem;
  }
</style>

<div class="experience">
{% for job in site.data.experience %}
  <div class="experience-entry">
    <h3>{{ job.organization }}</h3>
    <div class="experience-meta">
      <strong>{{ job.role }}</strong>{% if job.unit %} · {{ job.unit }}{% endif %}<br>
      {{ job.dates }} · {{ job.location }}
      {% if job.advisors %}
        <br>
        Advisor{% if job.advisors.size > 1 %}s{% endif %}:
        {% for advisor in job.advisors %}
          {% if advisor.url %}
            <a href="{{ advisor.url }}" target="_blank" rel="noopener noreferrer">{{ advisor.name }}</a>
          {%- else -%}
            {{ advisor.name }}
          {%- endif -%}
          {%- unless forloop.last %}, {% endunless %}
        {% endfor %}
      {% endif %}
    </div>
    {% if job.project %}
      <div class="experience-project">{{ job.project }}</div>
    {% endif %}
    <ul>
      {% for item in job.highlights %}
        <li>{{ item | markdownify | remove: '<p>' | remove: '</p>' | strip }}</li>
      {% endfor %}
    </ul>
    {% if job.links %}
      <div>
        {% for link in job.links %}
          {% assign first_char = link.url | slice: 0 %}
          {% if first_char == '/' %}
            {% assign link_href = link.url | relative_url %}
          {% else %}
            {% assign link_href = link.url %}
          {% endif %}
          <a href="{{ link_href }}" target="_blank" rel="noopener noreferrer">{{ link.name }}</a>{% unless forloop.last %} · {% endunless %}
        {% endfor %}
      </div>
    {% endif %}
  </div>
{% endfor %}
</div>
